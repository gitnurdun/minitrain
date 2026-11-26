"""Train with torchrun, or use one process for the reference run."""

import argparse
import json
import math
import os
import signal
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from . import checkpoint
from .data import BatchOrder, PackedTokens, read_manifest, sha256
from .model import ModelConfig, Transformer
from .parallel import Environment, ParallelModel, clip_gradients


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", choices=("ddp", "tp", "pp", "fsdp", "hybrid"), default="ddp")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--pipeline-schedule", choices=("gpipe", "1f1b"), default="1f1b")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--sync-every-microbatch", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--resume", default="none", help="none, auto, latest, or a checkpoint directory")
    parser.add_argument("--reshard-fsdp", action="store_true",
                        help="Resume an explicit FSDP checkpoint with 2 or 4 workers and dropout disabled")
    parser.add_argument("--emit-weights", action="store_true", help="Gather portable weights after the run")
    parser.add_argument("--profile", action="store_true", help="Write one short trace per rank")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--benchmark-warmup", type=int, help="Time subsequent steps; skip checkpoint and eval")
    parser.add_argument("--stop-after", type=int, help="Save and stop early without changing the LR schedule")
    parser.add_argument("--wall-minutes", type=float, help="Stop at the next report and save")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--global-batch", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--test-crash-at", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def validate(args, env):
    data_replicas = {"ddp": env.world, "fsdp": env.world, "hybrid": 2}.get(args.parallel, 1)
    positive = (args.global_batch, args.micro_batch, args.steps, args.log_every,
                args.eval_batches, args.eval_every, args.checkpoint_every)
    if min(positive) <= 0 or args.global_batch % (args.micro_batch * data_replicas):
        raise ValueError("Counts must be positive and global batch must divide into equal microbatches per replica")
    if not 0 <= args.warmup < args.steps or args.seed < 0:
        raise ValueError("Warmup must be shorter than training and the seed must be nonnegative")
    if args.parallel != "ddp" and (args.device != "cuda" or args.precision != "fp32"):
        raise ValueError("TP, PP, FSDP and hybrid require CUDA and FP32")
    workers = {"tp": (2, 4), "pp": (2,), "fsdp": (2, 4), "hybrid": (4,)}
    if args.parallel in workers and env.world not in workers[args.parallel]:
        expected = " or ".join(map(str, workers[args.parallel]))
        raise ValueError(f"{args.parallel} requires {expected} CUDA workers")
    if args.precision == "fp16" and args.device != "cuda":
        raise ValueError("FP16 requires CUDA")
    tp_degree = env.world if args.parallel == "tp" else 2 if args.parallel == "hybrid" else 1
    if args.heads % tp_degree or args.hidden % tp_degree:
        raise ValueError("Attention heads and SwiGLU hidden width must divide evenly across TP ranks")
    if args.parallel == "pp" and (args.layers % env.world or args.global_batch // args.micro_batch < env.world):
        raise ValueError("PP requires evenly divisible layers and at least one microbatch per stage")
    if args.parallel != "ddp" and (args.activation_checkpointing or args.sync_every_microbatch):
        raise ValueError("Activation recomputation and the synchronization ablation are DDP options")
    if args.reshard_fsdp:
        if args.parallel != "fsdp" or args.dropout != 0 or args.resume in ("none", "auto", "latest"):
            raise ValueError("Resharding needs FSDP, zero dropout, and an explicit source checkpoint")
        if Path(args.resume).resolve().parent == args.output.resolve():
            raise ValueError("Reshard into a fresh output directory")
    if args.learning_rate <= 0 or not 0 <= args.min_lr_ratio <= 1 or args.weight_decay < 0 or args.grad_clip <= 0:
        raise ValueError("Invalid optimizer settings")
    if args.stop_after is not None and not 0 < args.stop_after <= args.steps:
        raise ValueError("--stop-after must be between one and the planned number of updates")
    if args.wall_minutes is not None and args.wall_minutes <= 0:
        raise ValueError("--wall-minutes must be positive")
    if args.benchmark_warmup is not None:
        if not 0 <= args.benchmark_warmup < args.steps or args.resume != "none" or args.stop_after or args.wall_minutes:
            raise ValueError("Benchmark runs need a fresh, fixed-length run with at least one measured update")
    if args.test_crash_at is not None:
        if (args.parallel != "ddp" or env.world != 2 or args.resume != "auto"
                or not args.checkpoint_every < args.test_crash_at < args.steps
                or args.test_crash_at % args.checkpoint_every == 0):
            raise ValueError("Crash test requires two DDP ranks, auto-resume, and an uncommitted step")


def learning_rate(step, count, warmup, peak, floor):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, count - warmup - 1)
    return peak * (floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2)


def optimizer_for(model, args):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.learning_rate, betas=(0.9, 0.95), foreach=False)


def signature(args, env, model, digest):
    keys = ("parallel", "precision", "pipeline_schedule", "activation_checkpointing", "sync_every_microbatch",
            "deterministic", "device", "steps", "warmup", "seed", "global_batch", "micro_batch",
            "learning_rate", "min_lr_ratio", "weight_decay", "grad_clip")
    return {"model": asdict(model), "data_sha256": digest, "world_size": env.world,
            **{key: getattr(args, key) for key in keys}}


class Journal:
    def __init__(self, stream, env):
        self.stream = stream
        self.env = env
        self.attempt = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))

    def write(self, event, **values):
        if self.env.rank == 0:
            row = json.dumps({"event": event, "attempt": self.attempt, "unix_time": time.time(), **values},
                             allow_nan=False)
            print(row, flush=True)
            self.stream.write(row + "\n")
            self.stream.flush()


def make_profiler(args, env):
    if not args.profile:
        return nullcontext(None)
    from torch import profiler

    activities = [profiler.ProfilerActivity.CPU]
    if env.device.type == "cuda" and profiler.ProfilerActivity.CUDA in profiler.supported_activities():
        activities.append(profiler.ProfilerActivity.CUDA)
    return profiler.profile(activities=activities, schedule=profiler.schedule(wait=1, warmup=2, active=3),
                            on_trace_ready=lambda trace: trace.export_chrome_trace(
                                str(args.output / f"trace-rank-{env.rank}.json")))


def local_bytes(tensor):
    tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    return tensor.numel() * tensor.element_size()


def memory_by_rank(runner, optimizer):
    env = runner.env
    parameters = list(runner.module.parameters())
    values = torch.tensor([
        torch.cuda.max_memory_allocated(env.device) if env.device.type == "cuda" else 0,
        sum(local_bytes(p) for p in parameters),
        sum(local_bytes(p.grad) for p in parameters if p.grad is not None),
        sum(local_bytes(value) for state in optimizer.state.values() for value in state.values()
            if isinstance(value, torch.Tensor) and value.device.type == env.device.type),
    ], device=env.device, dtype=torch.int64)
    collected = [torch.empty_like(values) for _ in range(env.world)]
    if env.world > 1:
        dist.all_gather(collected, values)
    else:
        collected[0] = values
    keys = ("peak_allocated", "parameters", "gradients", "optimizer_state")
    return [dict(zip(keys, value.tolist())) for value in collected]


@torch.no_grad()
def evaluate(runner, tokens, order, scaler, args, journal, completed):
    count = min(args.eval_batches, order.steps_per_epoch)
    total = torch.zeros((), device=runner.env.device)
    for step in range(count):
        total += runner.batch_step(order.step(step), tokens, scaler, training=False)
    loss = float(runner.env.reduce(total)) / (runner.dp_size * count)
    journal.write("validation", step=completed, loss=loss, perplexity=math.exp(loss) if loss < 709 else None,
                  tokens=count * args.global_batch * args.sequence_length)


def train_update(runner, optim, scaler, train_set, batch, rate):
    for group in optim.param_groups:
        group["lr"] = rate
    optim.zero_grad(set_to_none=True)
    loss = runner.batch_step(batch, train_set, scaler, training=True)
    with torch.profiler.record_function("optimizer"):
        scaler.unscale_(optim)
        norm = clip_gradients(runner, runner.args.grad_clip)
        old_scale = scaler.get_scale()
        scaler.step(optim)
        scaler.update()
    return loss, norm, scaler.get_scale() < old_scale


def run(args, env, journal):
    manifest, digest = read_manifest(args.data)
    if env.rank == 0:
        for split, item in manifest["splits"].items():
            if sha256(args.data / f"{split}.bin") != item["sha256"]:
                raise ValueError(f"Packed {split} data differs from its manifest")
    env.barrier()
    config = ModelConfig(manifest["vocab_size"], args.sequence_length, args.layers,
                         args.width, args.heads, args.hidden, args.dropout)
    train_set = PackedTokens(args.data, "train", manifest, args.sequence_length)
    valid_set = PackedTokens(args.data, "valid", manifest, args.sequence_length)
    training_order = BatchOrder(train_set.blocks, args.global_batch, args.seed)
    validation_order = BatchOrder(valid_set.blocks, args.global_batch, args.seed, shuffle=False)

    torch.manual_seed(args.seed)
    model = Transformer(config, args.activation_checkpointing)
    parameters = sum(p.numel() for p in model.parameters())
    runner = ParallelModel(model, args, env)
    del model
    optim = optimizer_for(runner.module, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=args.precision == "fp16")
    torch.manual_seed(args.seed + 1 + env.rank)

    spec = signature(args, env, config, digest)
    current = checkpoint.latest(args.output)
    if args.resume in ("latest", "auto"):
        source = current
    else:
        source = Path(args.resume) if args.resume != "none" else None
    if args.resume == "latest" and source is None:
        raise FileNotFoundError("No committed checkpoint was found")
    if current and (source is None or source.resolve() != current.resolve()):
        raise ValueError("Resume the newest checkpoint or select a fresh output directory")
    completed, previous_world = (0, None)
    if source:
        completed, previous_world = checkpoint.load(source, spec, runner, optim, scaler,
                                                     allow_fsdp_reshard=args.reshard_fsdp)
    end = args.stop_after or args.steps
    if completed > end:
        raise ValueError("Checkpoint already passed the requested stop step")
    benchmark = args.benchmark_warmup is not None
    journal.write("start", step=completed, config=spec, parameters=parameters, data=manifest["source"],
                  train_tokens=manifest["splits"]["train"]["tokens"],
                  gpu=torch.cuda.get_device_name(env.device) if env.device.type == "cuda" else None,
                  visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  parallel_shape={"data": runner.dp_size, "tensor": runner.tp_size,
                                  "pipeline": env.world if runner.mode == "pp" else 1},
                  checkpoint=str(source) if source else None, resharded_from_workers=previous_world)

    signaled = False

    def request_stop(_signal, _frame):
        nonlocal signaled
        signaled = True

    signal.signal(signal.SIGUSR1, request_stop)
    start = time.monotonic()
    if not benchmark and completed == 0:
        evaluate(runner, valid_set, validation_order, scaler, args, journal, 0)
    env.synchronize()
    env.barrier()
    window_start, window_step = time.monotonic(), completed
    batch_tokens = args.global_batch * args.sequence_length
    window_loss = torch.zeros((), device=env.device)
    skipped = 0
    reason = "already complete"

    with make_profiler(args, env) as profiler:
        for index in range(completed, end):
            if benchmark and index == args.benchmark_warmup:
                env.synchronize()
                env.barrier()
                if env.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(env.device)
                window_start, window_step = time.monotonic(), index
                window_loss.zero_()
                skipped = 0
            rate = learning_rate(index, args.steps, args.warmup, args.learning_rate, args.min_lr_ratio)
            loss, norm, overflow = train_update(runner, optim, scaler, train_set, training_order.step(index), rate)
            window_loss += loss
            skipped += int(overflow)
            completed = index + 1
            if profiler:
                profiler.step()
            if completed == args.test_crash_at and journal.attempt == 0:
                journal.write("crash_injected", step=completed, rank=1)
                env.barrier()
                if env.rank == 1:
                    os.kill(os.getpid(), signal.SIGKILL)

            final = completed == end
            checkpoint_due = not benchmark and completed % args.checkpoint_every == 0
            eval_due = not benchmark and completed % args.eval_every == 0
            report = final or (not benchmark and (checkpoint_due or eval_due or completed % args.log_every == 0))
            if not report:
                continue
            env.synchronize()
            time_spent = torch.tensor(time.monotonic() - window_start, device=env.device)
            seconds = float(env.reduce(time_spent, dist.ReduceOp.MAX))
            updates = completed - window_step
            mean_loss = float(env.reduce(window_loss)) / (runner.dp_size * updates)
            grad_norm = float(norm)
            journal.write("benchmark" if benchmark else "train", step=completed, updates=updates,
                          tokens=updates * batch_tokens, tokens_seen=completed * batch_tokens,
                          loss=mean_loss, grad_norm=grad_norm if math.isfinite(grad_norm) else None,
                          lr=rate, skipped_updates=skipped, loss_scale=scaler.get_scale(),
                          tokens_per_second=updates * batch_tokens / seconds, seconds_per_step=seconds / updates,
                          memory_bytes=memory_by_rank(runner, optim))
            timed_out = args.wall_minutes and time.monotonic() - start >= 60 * args.wall_minutes
            stop = bool(int(env.reduce(torch.tensor(int(bool(signaled or timed_out)), device=env.device),
                                       dist.ReduceOp.MAX)))
            if not benchmark and (eval_due or final or stop):
                evaluate(runner, valid_set, validation_order, scaler, args, journal, completed)
            if not benchmark and (checkpoint_due or final or stop):
                before = time.monotonic()
                target = checkpoint.save(args.output, completed, spec, runner, optim, scaler)
                journal.write("checkpoint", step=completed, path=str(target), seconds=time.monotonic() - before)
            if final or stop:
                reason = "requested stop or wall budget" if stop or end < args.steps else "planned updates complete"
                break
            window_loss.zero_()
            skipped = 0
            env.synchronize()
            window_start, window_step = time.monotonic(), completed

    if args.emit_weights:
        checkpoint.save_portable_model(args.output / "weights.pt", runner)
    journal.write("end", step=completed, reason=reason, seconds=time.monotonic() - start)


def main():
    args = arguments()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    env = Environment(args.device)
    try:
        validate(args, env)
        if env.rank == 0:
            import fcntl

            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                log = args.output / "metrics.jsonl"
                if log.exists() and args.resume == "none":
                    raise FileExistsError(f"Use a fresh output directory: {args.output}")
                with log.open("a", encoding="utf-8") as stream:
                    env.barrier()
                    run(args, env, Journal(stream, env))
        else:
            env.barrier()
            run(args, env, Journal(None, env))
    finally:
        env.close()


if __name__ == "__main__":
    main()
