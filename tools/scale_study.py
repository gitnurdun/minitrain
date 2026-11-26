"""Compare four-GPU layouts and probe the largest fitting microbatch."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from .benchmark import TrainingRunError, run_configuration, summarize


LAYOUTS = ((2, "ddp"), (2, "fsdp"), (4, "ddp"), (4, "fsdp"), (4, "hybrid"))
MATCHED = ("--layers", "12", "--width", "768", "--heads", "12", "--hidden", "2048",
           "--sequence-length", "256", "--global-batch", "64", "--micro-batch", "4")
CAPACITY = ("--layers", "16", "--width", "1024", "--heads", "16", "--hidden", "2816",
            "--sequence-length", "768", "--global-batch", "64")


def idle(devices):
    command = ["nvidia-smi", "-i", ",".join(devices), "--query-gpu=memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    for _ in range(15):
        inventory = subprocess.check_output(command, text=True).splitlines()
        if len(inventory) != len(devices):
            raise RuntimeError("nvidia-smi did not return every requested GPU")
        values = [tuple(map(int, row.split(","))) for row in inventory]
        if all(memory < 64 and usage == 0 for memory, usage in values):
            return
        # Utilization can still reflect a launch whose worker processes just exited.
        time.sleep(1)
    raise RuntimeError(f"GPUs {','.join(devices)} are busy. Run on an idle group.")


def next_run(output, name):
    path = output / name
    retry = 1
    while path.exists() or path.with_suffix(".console.log").exists():
        path = output / f"{name}-retry{retry}"
        retry += 1
    return path


def measure_capacity(data, output, mode, devices):
    attempts = []
    candidates = (32, 16, 8, 4, 2, 1) if mode == "hybrid" else (16, 8, 4, 2, 1)
    for batch in candidates:
        idle(devices)
        tag = next_run(output, f"capacity-{mode}-b{batch}")
        try:
            run = run_configuration(data, tag, 4, mode, (*CAPACITY, "--micro-batch", str(batch)),
                                    warmup=1, timed=2)
        except TrainingRunError as error:
            log = error.console.read_text(encoding="utf-8", errors="replace")
            if "CUDA out of memory" in log or "torch.OutOfMemoryError" in log:
                status = "cuda_oom"
            elif ("undefined symbol: nvmlDeviceGetNvLinkRemoteDeviceType" in log
                  and (tag / "metrics.jsonl").is_file()):
                # Older drivers can fail during PyTorch's OOM diagnostics.
                status = "nvml_allocator_error"
            else:
                raise
            attempts.append({"microbatch": batch, "status": status})
            continue
        attempts.append({"microbatch": batch, "status": "fit", "measurement": run})
        break
    return attempts


def write_report(path, report):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "throughput", "capacity", "profile", "placement"), default="all")
    parser.add_argument("--resume-study", action="store_true", help="Keep completed measurements in this study")
    args = parser.parse_args()
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 4 or len(set(devices)) != 4 or not all(devices):
        parser.error("Set CUDA_VISIBLE_DEVICES to four distinct NVIDIA GPU IDs")
    args.output.mkdir(parents=True, exist_ok=args.resume_study)
    with (args.output / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study(args, devices)


def study(args, devices):
    path = args.output / "scale-study.json"
    digest = hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest()
    if args.resume_study:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["visible_devices"] != devices or report["data_sha256"] != digest:
            raise ValueError("Resume requires the original physical GPU order and packed dataset")
    else:
        report = {"visible_devices": devices, "data_sha256": digest, "throughput": {}, "capacity": {}, "profiles": []}
        write_report(path, report)

    if args.phase in ("all", "throughput"):
        for workers, mode in LAYOUTS:
            case = f"{mode}-{workers}"
            if case in report["throughput"]:
                continue
            runs = []
            for repeat in (1, 2):
                idle(devices[:workers])
                runs.append(run_configuration(args.data, next_run(args.output, f"{case}-r{repeat}"), workers, mode,
                                              MATCHED, warmup=4, timed=10))
            report["throughput"][case] = summarize(runs)
            write_report(path, report)

    if args.phase in ("all", "capacity"):
        for mode in ("ddp", "fsdp", "hybrid"):
            if mode in report["capacity"]:
                continue
            report["capacity"][mode] = measure_capacity(args.data, args.output, mode, devices)
            write_report(path, report)

    if args.phase in ("all", "profile") and not report["profiles"]:
        idle(devices)
        directory = next_run(args.output, "trace-hybrid-4")
        run_configuration(args.data, directory, 4, "hybrid", MATCHED, warmup=3, timed=3, profile=True)
        report["profiles"] = sorted(str(path.relative_to(args.output)) for path in directory.glob("trace-rank-*.json"))
        if len(report["profiles"]) != 4:
            raise RuntimeError("Expected one hybrid GPU trace per rank")
        write_report(path, report)

    if args.phase == "placement" and not report.get("placement"):
        paired = devices
        interleaved = [devices[index] for index in (0, 2, 1, 3)]
        report["placement"] = {}
        # Alternate orders so a warm server does not favor a single mapping.
        runs = {"paired": [], "interleaved": []}
        layouts = (("paired", paired), ("interleaved", interleaved))
        for repeat in (1, 2):
            for name, order in layouts if repeat == 1 else reversed(layouts):
                idle(devices)
                child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(order)}
                result = run_configuration(args.data, next_run(args.output, f"{name}-r{repeat}"), 4, "hybrid", MATCHED,
                                           warmup=4, timed=10, child_env=child_env)
                runs[name].append(result)
        for name, order in (("paired", paired), ("interleaved", interleaved)):
            report["placement"][name] = {"physical_rank_order": order, **summarize(runs[name])}
        write_report(path, report)


if __name__ == "__main__":
    main()
