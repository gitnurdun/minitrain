"""Run the causal, batch placement, update equivalence and restart tests."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from minitrain.checkpoint import latest, load_file
from minitrain.data import BatchOrder, rank_batches
from minitrain.model import ModelConfig, Transformer


def local_tests():
    torch.manual_seed(2)
    model = Transformer(ModelConfig(128, 16, 2, 48, 4, 96)).eval()
    original = torch.randint(128, (2, 16))
    changed = original.clone()
    changed[:, 9:] = (changed[:, 9:] + 1) % 128
    torch.testing.assert_close(model(original)[:, :9], model(changed)[:, :9])
    ordering = BatchOrder(100, 8, 17)
    first_epoch = np.concatenate([ordering.step(i) for i in range(ordering.steps_per_epoch)])
    assert len(np.unique(first_epoch)) == 96
    batches = ordering.step(14)
    np.testing.assert_array_equal(batches, BatchOrder(100, 8, 17).step(14))
    rank0, rank1 = (rank_batches(batches, 2, rank, 2) for rank in range(2))
    np.testing.assert_array_equal(np.stack((rank0, rank1), axis=1).ravel(), batches)


def launch(data, output, world, mode, steps, *extra, elastic=False):
    prefix = [sys.executable, "-m"]
    if world > 1:
        prefix += ["torch.distributed.run", "--standalone", f"--nproc-per-node={world}",
                   f"--max-restarts={int(elastic)}", "-m"]
    command = prefix + ["minitrain.train", "--data", str(data), "--output", str(output),
                        "--parallel", mode, "--steps", str(steps), "--warmup", "0",
                        "--layers", "2", "--width", "64", "--heads", "4", "--hidden", "128",
                        "--sequence-length", "32", "--global-batch", "8", "--micro-batch", "2",
                        "--eval-batches", "2", "--log-every", "1", "--deterministic",
                        "--emit-weights", *extra]
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(".console.log")
    print(f"Verifying {output.name}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        job = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=240)
    if job.returncode:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        raise RuntimeError("\n".join(lines[-50:]))
    return output


def compare_weights(left, right, *, update=False):
    first, second = (load_file(path / "weights.pt") for path in (left, right))
    atol, rtol = (5e-6, 5e-4) if update else (1e-7, 1e-6)
    torch.testing.assert_close(first, second, atol=atol, rtol=rtol)
    return max(float((first[name] - second[name]).abs().max()) for name in first)


def checkpoint_state(path):
    checkpoint = latest(path)
    if (checkpoint / "shards").is_dir():
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        portable = path / "verify-state.pt"
        dcp_to_torch_save(checkpoint / "shards", portable)
        state = {"sharded": load_file(portable)}
        portable.unlink()
    else:
        state = {item.name: load_file(item) for item in checkpoint.glob("rank-*.pt")}
    state.update({item.name: load_file(item) for item in checkpoint.glob("rng-*.pt")})
    state["commit"] = json.loads((checkpoint / "commit.json").read_text(encoding="utf-8"))
    return state


def verify_state(left, right):
    difference = compare_weights(left, right)
    compare_state(checkpoint_state(left), checkpoint_state(right))
    return difference


def compare_state(left, right, *, atol=1e-7, rtol=1e-6):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            compare_state(left[key], right[key], atol=atol, rtol=rtol)
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            compare_state(first, second, atol=atol, rtol=rtol)
    else:
        assert left == right, (left, right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(2, 4), default=2)
    parser.add_argument("--modes", nargs="+", choices=("ddp", "tp", "pp", "fsdp", "hybrid"))
    parser.add_argument("--skip-crash", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--crash-only", action="store_true")
    scope.add_argument("--reshard-only", action="store_true")
    args = parser.parse_args()
    modes = args.modes or (["ddp", "tp", "pp", "fsdp"] if args.workers == 2 else ["ddp", "tp", "fsdp", "hybrid"])
    if ("hybrid" in modes and args.workers != 4) or ("pp" in modes and args.workers != 2):
        parser.error("Hybrid needs four workers. Pipeline needs two.")
    if args.reshard_only and args.workers != 4:
        parser.error("The reshard test needs four visible workers")
    torch.set_num_threads(1)
    local_tests()
    def execute(name, workers, mode, steps, *extra, elastic=False):
        return launch(args.data, args.output / name, workers, mode, steps, *extra, elastic=elastic)

    report = {"causality_and_batch_order": "passed", "update_max_abs_difference": {}, "resume_max_abs_difference": {}}
    if not args.crash_only and not args.reshard_only:
        clipping = ("--grad-clip", "0.05") if args.workers == 4 else ()
        reference = execute("reference", 1, "ddp", 1, *clipping)
        for mode in modes:
            compared = execute(f"{mode}-update", args.workers, mode, 1, *clipping)
            report["update_max_abs_difference"][mode] = compare_weights(reference, compared, update=True)
            precision = ("--precision", "fp16", "--dropout", "0.1") if mode == "ddp" else ()
            straight = execute(f"{mode}-straight", args.workers, mode, 5, *precision, *clipping)
            execute(f"{mode}-resumed", args.workers, mode, 5, *precision, *clipping, "--stop-after", "2")
            resumed = execute(f"{mode}-resumed", args.workers, mode, 5, *precision, *clipping, "--resume", "latest")
            report["resume_max_abs_difference"][mode] = verify_state(straight, resumed)

    if args.crash_only or (not args.skip_crash and not args.reshard_only):
        plain = execute("crash-reference", 2, "ddp", 9, "--checkpoint-every", "4")
        recovered = execute("crash-recovered", 2, "ddp", 9, "--checkpoint-every", "4",
                            "--resume", "auto", "--test-crash-at", "6", elastic=True)
        events = [json.loads(line) for line in (recovered / "metrics.jsonl").read_text().splitlines()]
        restart = next(event for event in events if event["event"] == "start" and event["attempt"] == 1)
        failed_at = next(event for event in events if event["event"] == "crash_injected")
        assert restart["step"] == 4 and failed_at["step"] == 6
        report["crash_drill"] = {"failed_after_update": 6, "restored_update": 4, "replayed_updates": 2,
                                 "recovery_seconds": restart["unix_time"] - failed_at["unix_time"],
                                 "max_abs_difference": verify_state(plain, recovered)}

    if args.reshard_only or (args.workers == 4 and "fsdp" in modes and not args.crash_only):
        report["fsdp_reshard"] = {}
        for old, new in ((2, 4), (4, 2)):
            tag = f"{old}-to-{new}"
            reference = execute(f"reshard-{tag}-reference", new, "fsdp", 5, "--grad-clip", "0.05")
            source = execute(f"reshard-{tag}-source", old, "fsdp", 5, "--grad-clip", "0.05", "--stop-after", "2")
            resumed = execute(f"reshard-{tag}-resumed", new, "fsdp", 5, "--grad-clip", "0.05",
                              "--resume", str(latest(source)), "--reshard-fsdp")
            distance = compare_weights(reference, resumed, update=True)
            expected = checkpoint_state(reference)["sharded"]
            actual = checkpoint_state(resumed)["sharded"]
            compare_state(expected, actual, atol=5e-6, rtol=5e-4)
            events = (json.loads(row) for row in (resumed / "metrics.jsonl").read_text().splitlines())
            start = next(row for row in events if row["event"] == "start")
            assert start["step"] == 2 and start["resharded_from_workers"] == old
            report["fsdp_reshard"][tag] = {"restored_update": start["step"],
                                            "largest_weight_difference": distance,
                                            "optimizer_state": "within tolerance"}

    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "verification.json").write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
