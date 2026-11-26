"""Run matched, repeated benchmarks and capture separate short traces."""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


CASES = {
    "ddp-1-fp32": (1, "ddp", ()),
    "ddp-2-fp32": (2, "ddp", ()),
    "tp-2-fp32": (2, "tp", ()),
    "pp-2-1f1b": (2, "pp", ()),
    "pp-2-gpipe": (2, "pp", ("--pipeline-schedule", "gpipe")),
    "fsdp-2-fp32": (2, "fsdp", ()),
    "ddp-1-fp16": (1, "ddp", ("--precision", "fp16")),
    "ddp-2-fp16": (2, "ddp", ("--precision", "fp16")),
    "ddp-2-fp16-sync-all": (2, "ddp", ("--precision", "fp16", "--sync-every-microbatch")),
    "ddp-2-fp16-recompute": (2, "ddp", ("--precision", "fp16", "--activation-checkpointing")),
    "ddp-2-memory": (2, "ddp", ()),
    "fsdp-2-memory": (2, "fsdp", ()),
}
PROFILE_CASES = ("ddp-2-fp32", "tp-2-fp32", "pp-2-1f1b", "pp-2-gpipe", "fsdp-2-fp32")


def configuration(case):
    workers, mode, options = CASES[case]
    if case.endswith("-memory"):
        options += ("--layers", "12", "--width", "768", "--heads", "12", "--hidden", "2048",
                    "--micro-batch", "4")
    return workers, mode, options


class TrainingRunError(RuntimeError):
    def __init__(self, console, lines):
        self.console = console
        super().__init__("\n".join(lines[-45:]))


def run_configuration(data, output, workers, mode, options, warmup, timed, profile=False, *, child_env=None):
    prefix = [sys.executable, "-m"]
    if workers > 1:
        prefix += ["torch.distributed.run", "--standalone", f"--nproc-per-node={workers}", "-m"]
    if profile:
        options += ("--profile",)
    steps = warmup + timed
    command = prefix + ["minitrain.train", "--data", str(data), "--output", str(output),
                        "--parallel", mode, "--steps", str(steps), "--warmup", str(warmup),
                        "--benchmark-warmup", str(warmup), *options]
    output.parent.mkdir(parents=True, exist_ok=True)
    print(output.name, flush=True)
    console = output.with_suffix(".console.log")
    with console.open("w", encoding="utf-8") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=240, env=child_env)
    if process.returncode:
        lines = console.read_text(encoding="utf-8", errors="replace").splitlines()
        raise TrainingRunError(console, lines)
    entries = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    start = next(row for row in entries if row["event"] == "start")
    result = next(row for row in entries if row["event"] == "benchmark")
    return {"parameters": start["parameters"], "dataset": start["data"],
            "parallel_shape": start.get("parallel_shape"), **result}


def run(data, output, case, warmup, timed, profile=False):
    workers, mode, options = configuration(case)
    return run_configuration(data, output, workers, mode, options, warmup, timed, profile)


def summarize(runs):
    return {"parameters": runs[0]["parameters"], "dataset": runs[0]["dataset"],
            "tokens_per_second": statistics.median(run["tokens_per_second"] for run in runs),
            "seconds_per_step": statistics.median(run["seconds_per_step"] for run in runs),
            "peak_allocated_bytes": max(memory["peak_allocated"] for run in runs for memory in run["memory_bytes"]),
            "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--timed", type=int, default=24)
    parser.add_argument("--no-profile", action="store_true")
    args = parser.parse_args()
    if min(args.repetitions, args.timed) <= 0 or args.warmup < 0:
        parser.error("Use positive repetitions and timed updates, and nonnegative warmup")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for case in args.cases:
        warmup, timed = (4, 10) if case.endswith("-memory") else (args.warmup, args.timed)
        results = [run(args.data, args.output / f"{case}-r{repeat + 1}", case, warmup, timed)
                   for repeat in range(args.repetitions)]
        summary[case] = summarize(results)
        (args.output / "benchmarks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.no_profile:
        for case in args.cases:
            if case in PROFILE_CASES:
                run(args.data, args.output / f"trace-{case}", case, 3, 3, profile=True)


if __name__ == "__main__":
    main()
