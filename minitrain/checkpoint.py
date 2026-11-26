"""Publish complete update-boundary checkpoints on the shared filesystem."""

import json
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist


def latest(directory):
    candidates = sorted(directory.glob("step-[0-9]" + "[0-9]" * 7))
    complete = [p for p in candidates if (p / "commit.json").is_file()]
    return complete[-1] if complete else None


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_file(path, state):
    with path.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())


def load_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def rng_state(env):
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(env.device) if env.device.type == "cuda" else None}


def restore_rng(state, env):
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], env.device)


def save(directory, step, signature, runner, optimizer, scaler):
    env, mode = runner.env, runner.mode
    target = directory / f"step-{step:08d}"
    staging = directory / f".step-{step:08d}.partial"
    if env.rank == 0:
        if target.exists():
            raise FileExistsError(target)
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
    env.barrier()

    rng = rng_state(env)
    save_file(staging / f"rng-{env.rank:02d}.pt", rng)
    if mode in ("fsdp", "tp", "hybrid"):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        model, optim = get_state_dict(runner.module, optimizer)
        dcp.save({"model": model, "optimizer": optim}, checkpoint_id=staging / "shards")
    elif mode == "pp" or env.rank == 0:
        save_file(staging / f"rank-{env.rank:02d}.pt", {
            "model": runner.module.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        })

    env.barrier()
    if env.rank == 0:
        info = {"format": 1, "completed_updates": step, "signature": signature}
        with (staging / "commit.json").open("w", encoding="utf-8") as stream:
            json.dump(info, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_dir(staging)
        os.replace(staging, target)
        sync_dir(directory)
    env.barrier()
    # Checkpoint I/O is transparent to the uninterrupted RNG stream.
    restore_rng(rng, env)
    return target


def load(path, signature, runner, optimizer, scaler, *, allow_fsdp_reshard=False):
    env, mode = runner.env, runner.mode
    info = json.loads((path / "commit.json").read_text(encoding="utf-8"))
    previous = info["signature"]
    changed = previous != signature
    can_reshard = (allow_fsdp_reshard and mode == "fsdp" and signature["model"]["dropout"] == 0
                   and {previous["world_size"], env.world} == {2, 4}
                   and {**previous, "world_size": env.world} == signature)
    if info["format"] != 1 or (changed and not can_reshard):
        raise ValueError("Checkpoint is incompatible with this run's model, data, schedule or topology")

    if mode in ("fsdp", "tp", "hybrid"):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        model, optim = get_state_dict(runner.module, optimizer)
        state = {"model": model, "optimizer": optim}
        dcp.load(state, checkpoint_id=path / "shards")
        set_state_dict(runner.module, optimizer,
                       model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    else:
        rank = env.rank if mode == "pp" else 0
        state = load_file(path / f"rank-{rank:02d}.pt")
        runner.module.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
    if not changed:
        restore_rng(load_file(path / f"rng-{env.rank:02d}.pt"), env)
    return info["completed_updates"], previous["world_size"] if changed else None


def save_portable_model(path, runner):
    """Gather model weights for verification when explicitly requested."""
    env = runner.env
    from torch.distributed.tensor import DTensor

    weights = {name: (value.full_tensor() if isinstance(value, DTensor) else value).detach().cpu()
               for name, value in runner.module.state_dict().items()}
    if runner.mode == "pp":
        pieces = [None] * env.world if env.rank == 0 else None
        dist.gather_object(weights, pieces, dst=0)
        if env.rank == 0:
            weights = {name: tensor for piece in pieces for name, tensor in piece.items()}
    if env.rank == 0:
        staging = Path(str(path) + ".partial")
        save_file(staging, weights)
        os.replace(staging, path)
    env.barrier()
