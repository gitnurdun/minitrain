"""Summarize compute and communication overlap from the GPU trace lanes."""

import argparse
import json
from collections import Counter
from pathlib import Path


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
    return merged


def intersection(first, second):
    duration = 0.0
    left = right = 0
    while left < len(first) and right < len(second):
        start1, end1 = first[left]
        start2, end2 = second[right]
        duration += max(0, min(end1, end2) - max(start1, start2))
        if end1 <= end2:
            left += 1
        else:
            right += 1
    return duration


def summary(path):
    trace = json.loads(path.read_text(encoding="utf-8"))
    compute, comm = [], []
    collectives = Counter()
    for event in trace["traceEvents"]:
        if event.get("cat") != "kernel" or "dur" not in event:
            continue
        name = event["name"].casefold()
        interval = (event["ts"], event["ts"] + event["dur"])
        if "nccl" in name:
            comm.append(interval)
            kind = next((key for key in ("allreduce", "allgather", "reducescatter", "sendrecv") if key in name), "other")
            collectives[kind] += 1
        else:
            compute.append(interval)
    compute, comm = union(compute), union(comm)
    total_comm = sum(end - start for start, end in comm)
    return {"gpu_kernels_present": bool(compute or comm), "collective_kernel_counts": dict(collectives),
            "communication_ms": total_comm / 1000,
            "overlap_ms": intersection(compute, comm) / 1000,
            "overlap_fraction": intersection(compute, comm) / total_comm if total_comm else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = {str(path.relative_to(args.directory)): summary(path)
               for path in sorted(args.directory.glob("trace-*/trace-rank-*.json"))}
    if not results:
        parser.error("No profiler traces found")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
