"""Learning curves from the training logs: python -m unseen_red.curves RUNS OUTPUT

Reads RUNS/<setup>_s<seed>/*.monitor.csv, one file per environment, and writes the mean and the
median training reward per attacker in blocks of 50,000 steps. The defender explores during
training, so these rewards are lower than those of the evaluation.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

BLOCK = 50_000


def curve(run):
    """Rows of one training."""
    info = json.loads((run / "run.json").read_text())
    logs = sorted(run.glob("*.monitor.csv"))
    rewards = defaultdict(list)
    for log in logs:
        with log.open() as file:
            next(file)  # a comment with the start time
            steps = 0
            for row in csv.DictReader(file):
                steps += int(row["l"]) * len(logs)  # the environments run side by side
                rewards[row["red"], (steps - 1) // BLOCK].append(float(row["r"]))
    return [{"setup": info["setup"], "training_seed": info["seed"], "red": red,
             "steps": (block + 1) * BLOCK, "episodes": len(values),
             "mean": round(mean(values), 2), "median": round(median(values), 2)}
            for (red, block), values in sorted(rewards.items())]


def main():
    parser = argparse.ArgumentParser(description="Summarise the training logs.")
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [row for run in sorted(args.runs.glob("*_s*")) for row in curve(run)]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
