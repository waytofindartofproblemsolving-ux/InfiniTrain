"""Compare complete Llama steps and the historical last-visible-Adam window."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sqlite3
import sys

# Include copies introduced by the new paths even when they serve more than
# one view. Keep the full list for auditing other work such as GQA and casts.
MOVES = {
    "SliceForwardKernel",
    "SliceBackwardKernel",
    "TransposeForwardKernel",
    "TransposeBackwardKernel",
    "MergeSplitGradKernel",
    "CopyStridedKernel",
}
ADAM = "AdamAccumulateGradKernel"


def read_trace(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        kernels = list(
            db.execute(
                "SELECT start, end, value, 0 FROM CUPTI_ACTIVITY_KIND_KERNEL "
                "JOIN StringIds ON shortName = id ORDER BY start"
            )
        )
        copies = []
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMCPY'"
        ).fetchone():
            copies = list(
                db.execute(
                    "SELECT start, end, 'memcpy/' || copyKind, bytes "
                    "FROM CUPTI_ACTIVITY_KIND_MEMCPY"
                )
            )
    return kernels, copies


def summarize(path, steps, writer, label):
    kernels, copies = read_trace(path)
    starts = [
        start for start, _, name, _ in kernels if name == "EmbeddingForwardKernel"
    ]
    if len(starts) != steps or len(set(starts)) != steps:
        raise ValueError(f"{path} has {len(starts)} embeddings, expected {steps}")
    adam = Counter()
    stop = 0
    for start, end, name, _ in kernels:
        if name == ADAM:
            adam[bisect_right(starts, start)] += 1
            stop = max(stop, end)
    counts = [adam[i] for i in range(2, steps + 1)]
    print(f"{label}  Adam calls per step from step 2  {counts}")
    if not all(counts) or len(set(counts[:-1])) != 1:
        raise ValueError(f"{path} has missing or inconsistent optimizer steps")
    if counts[-1] != counts[0]:
        print(
            f"Warning: {label} step {steps} has {counts[-1]} visible Adam calls, "
            f"expected {counts[0]}. Use the closed window for comparison.",
            file=sys.stderr,
        )

    results = {}
    for window, limit, length in (
        ("closed", starts[-1], steps - 2),
        ("last_visible_adam", stop, steps - 1),
    ):
        stats = defaultdict(Counter)
        for start, end, name, size in kernels + copies:
            if starts[1] <= start < limit and end <= limit:
                stats[name]["instances"] += 1
                stats[name]["duration_ns"] += end - start
                stats[name]["bytes"] += size
        count = duration = 0
        for name, data in sorted(stats.items()):
            writer.writerow(
                [
                    label,
                    window,
                    name,
                    data["instances"],
                    data["duration_ns"],
                    data["bytes"],
                    name in MOVES,
                ]
            )
            if name in MOVES:
                count += data["instances"]
                duration += data["duration_ns"]
        print(
            f"{label}  {window}  steps 2–{length+1}  {count} calls  "
            f"{count / length:.2f} per step  {duration / 1e6:.3f} ms total"
        )
        results[window] = count
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("kernels.csv"))
    args = parser.parse_args()
    if args.steps < 3:
        parser.error("At least three steps are required for a closed window")
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "version",
                "window",
                "operation",
                "instances",
                "duration_ns",
                "bytes",
                "counted",
            ]
        )
        base = summarize(args.base, args.steps, writer, "base")
        candidate = summarize(args.candidate, args.steps, writer, "candidate")
    for window, count in base.items():
        if not count:
            raise ValueError(f"No baseline movement kernels found in {window}")
        print(f"{window}  Call reduction  {1 - candidate[window] / count:.2%}")


if __name__ == "__main__":
    main()
