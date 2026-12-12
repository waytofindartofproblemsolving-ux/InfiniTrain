"""Run paired CUDA microbenchmarks built from cuda_view_microbench.cc."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess


def measure(binary, prefix, pattern):
    data = defaultdict(list)
    with prefix.with_suffix(".csv").open("w") as csvfile, prefix.with_suffix(
        ".log"
    ).open("w") as logfile:
        subprocess.run(
            [binary, pattern],
            cwd=prefix.parent,
            check=True,
            stdout=csvfile,
            stderr=logfile,
        )
    with prefix.with_suffix(".csv").open() as csvfile:
        for row in csv.DictReader(csvfile):
            samples = data[row["op"]]
            duration = float(row["us"])
            if len(samples) != int(row["trial"]) or not (0 < duration < math.inf):
                raise ValueError(f"Invalid trial in {prefix}: {row}")
            samples.append(duration)
    if not data or any(len(samples) != 9 for samples in data.values()):
        raise ValueError(f"Empty or incomplete microbenchmark output in {prefix}")
    return {name: median(samples) for name, samples in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "output", type=Path, help="New directory for raw and summary CSV"
    )
    parser.add_argument("--filter", default="", help="Operation substring")
    args = parser.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not gpu or "," in gpu:
        parser.error("Set CUDA_VISIBLE_DEVICES to one available GPU")
    binaries = {"base": args.baseline.resolve(), "cand": args.candidate.resolve()}
    args.output.mkdir(parents=True)
    metadata = {
        "device": gpu,
        "filter": args.filter,
        "sha256": {
            name: sha256(path.read_bytes()).hexdigest()
            for name, path in binaries.items()
        },
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rounds = defaultdict(lambda: defaultdict(list))
    for index in range(3):
        for name in (("cand", "base") if index % 2 else ("base", "cand")):
            result = measure(
                binaries[name], args.output / f"{name}-{index}", args.filter
            )
            for op, us in result.items():
                rounds[op][name].append(us)
    with (args.output / "summary.csv").open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            ["op", "base_us", "cand_us", "delta_pct", "base_round_us", "cand_round_us"]
        )
        for op, values in rounds.items():
            base, cand = values["base"], values["cand"]
            if len(base) != 3 or len(cand) != 3:
                raise ValueError(f"Missing paired samples for {op}")
            b, c = median(base), median(cand)
            writer.writerow([op, b, c, round(100 * (c / b - 1), 2), base, cand])
    print((args.output / "summary.csv").read_text())


if __name__ == "__main__":
    main()
