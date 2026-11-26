"""Work placement and communication for the four training modes."""

import os
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.profiler import record_function

from .data import rank_batches
from .model import Stage


class Environment:
    def __init__(self, device):
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device("cuda", local) if device == "cuda" else torch.device("cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        if self.world > 1:
            if self.device.type == "cuda":
                # This engine is single-node. Keep NCCL's socket bootstrap local.
                os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
            timeout = timedelta(minutes=2)
            store, _, _ = next(dist.rendezvous("env://", rank=self.rank, world_size=self.world, timeout=timeout))
            # torchrun keeps its store alive when replacing a failed worker group.
            # New ranks must not read NCCL bootstrap keys from the previous group.
            attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
            store = dist.PrefixStore(f"minitrain-attempt-{attempt}", store)
            dist.init_process_group("nccl" if device == "cuda" else "gloo",
                                    store=store, rank=self.rank, world_size=self.world, timeout=timeout,
                                    device_id=self.device if device == "cuda" else None)

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def reduce(self, tensor, op=dist.ReduceOp.SUM):
        if self.world > 1:
            dist.all_reduce(tensor, op=op)
        return tensor

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()


def cross_entropy(logits, target):
    return F.cross_entropy(logits.flatten(0, 1).float(), target.reshape(-1))


def tensor_parallel(model, mesh):
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    for block in model.blocks:
        parallelize_module(block, mesh, {
            "attention.query": ColwiseParallel(), "attention.key": ColwiseParallel(),
            "attention.value": ColwiseParallel(), "attention.out": RowwiseParallel(),
            "gate": ColwiseParallel(), "up": ColwiseParallel(), "down": RowwiseParallel(),
        })
        block.attention.heads //= mesh.size()


def clip_gradients(runner, limit):
    model, mode, env = runner.module, runner.mode, runner.env
    if mode == "ddp":
        return nn.utils.clip_grad_norm_(model.parameters(), limit)

    gradients = []
    unique = []
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad
        if isinstance(gradient, DTensor):
            mesh = gradient.device_mesh
            coordinate = mesh.get_coordinate()
            local = gradient.to_local()
            owned = all(not placement.is_replicate() or index == 0
                        for placement, index in zip(gradient.placements, coordinate))
            # Hybrid FSDP can shard a replicated TP weight over the DP submesh only.
            if "tp" not in (mesh.mesh_dim_names or ()) and runner.tp_rank != 0:
                owned = False
        else:
            local = gradient
            owned = runner.tp_rank == 0
        gradients.append(local)
        if owned:
            unique.append(local)
    squares = (torch.stack(torch._foreach_norm(unique)).float().square().sum() if unique
               else torch.zeros((), device=env.device))
    norm = env.reduce(squares).sqrt()
    coefficient = (limit / (norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(gradients, coefficient)
    return norm


class ParallelModel:
    def __init__(self, model, args, env):
        self.env = env
        self.args = args
        self.mode = args.parallel
        self.dp_rank = env.rank if self.mode in ("ddp", "fsdp") else 0
        self.dp_size = env.world if self.mode in ("ddp", "fsdp") else 1
        self.tp_rank = 0
        self.tp_size = env.world if self.mode == "tp" else 1
        self.training_schedule = self.validation_schedule = None
        module = Stage(model, env.rank, env.world) if self.mode == "pp" else model
        self.module = module.to(env.device)

        if self.mode == "hybrid":
            mesh = init_device_mesh(env.device.type, (2, 2), mesh_dim_names=("dp", "tp"))
            self.dp_size, self.tp_size = mesh.shape
            self.dp_rank, self.tp_rank = mesh.get_coordinate()
            tensor_parallel(self.module, mesh["tp"])
            self.shard_model(mesh["dp"])
        elif self.mode == "tp":
            mesh = init_device_mesh(env.device.type, (env.world,), mesh_dim_names=("tp",))
            self.tp_rank = mesh.get_local_rank()
            tensor_parallel(self.module, mesh)
        elif self.mode == "fsdp":
            mesh = init_device_mesh(env.device.type, (env.world,), mesh_dim_names=("dp",))
            self.shard_model(mesh)
        elif self.mode == "pp":
            self.make_pipeline(model.config)

        self.forward_model = self.module
        if self.mode == "ddp" and env.world > 1:
            devices = [env.device.index] if env.device.type == "cuda" else None
            self.forward_model = DistributedDataParallel(self.module, device_ids=devices,
                                                         broadcast_buffers=False,
                                                         gradient_as_bucket_view=True)

    def shard_model(self, mesh):
        from torch.distributed.fsdp import fully_shard

        for block in self.module.blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=True)
        fully_shard(self.module, mesh=mesh, reshard_after_forward=False)

    def make_pipeline(self, config):
        from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

        env = self.env
        sample = (self.args.micro_batch, config.sequence_length)
        hidden = (*sample, config.width)
        first, last = env.rank == 0, env.rank == env.world - 1
        inputs = torch.empty(sample if first else hidden, device=env.device,
                             dtype=torch.long if first else torch.float32)
        outputs = torch.empty((*sample, config.vocab_size) if last else hidden, device=env.device)
        count = self.args.global_batch // self.args.micro_batch
        stage = PipelineStage(self.module, env.rank, env.world, env.device, inputs, outputs)
        schedule = Schedule1F1B if self.args.pipeline_schedule == "1f1b" else ScheduleGPipe
        self.training_schedule = schedule(stage, count, loss_fn=cross_entropy, scale_grads=True)
        # Keep forward-only stage buffers separate from buffers used for backward.
        eval_stage = PipelineStage(self.module, env.rank, env.world, env.device, inputs, outputs)
        self.validation_schedule = ScheduleGPipe(eval_stage, count)

    def pipeline_step(self, blocks, tokens, training):
        x, y = tokens.batch(blocks, self.env.device)
        first, last = self.env.rank == 0, self.env.rank == self.env.world - 1
        inputs = (x.contiguous(),) if first else ()
        if training:
            losses = []
            self.training_schedule.step(*inputs, target=y.contiguous() if last else None, losses=losses)
            if last:
                return torch.stack(losses).detach().mean()
        else:
            logits = self.validation_schedule.step(*inputs)
            if last:
                return cross_entropy(logits, y)
        return torch.zeros((), device=self.env.device)

    def batch_step(self, blocks, tokens, scaler, training):
        env = self.env
        self.forward_model.train(training)
        if self.mode == "pp":
            with record_function("pipeline/train" if training else "pipeline/validate"):
                return self.pipeline_step(blocks, tokens, training)

        batches = rank_batches(blocks, self.args.micro_batch, self.dp_rank, self.dp_size)
        loss_sum = torch.zeros((), device=env.device)
        for i, batch in enumerate(batches):
            x, y = tokens.batch(batch, env.device)
            delay = (training and self.mode == "ddp" and env.world > 1
                     and i < len(batches) - 1 and not self.args.sync_every_microbatch)
            sync = self.forward_model.no_sync() if delay else nullcontext()
            with sync:
                with record_function("forward"), torch.autocast(
                    env.device.type, dtype=torch.float16, enabled=self.args.precision == "fp16"
                ):
                    net = self.forward_model if training else self.module
                    loss = cross_entropy(net(x), y) / len(batches)
                if training:
                    with record_function("backward"):
                        scaler.scale(loss).backward()
            loss_sum += loss.detach()
        if self.tp_rank != 0:
            loss_sum.zero_()
        return loss_sum
