"""Train every setup of a config with every seed: python -m unseen_red.train_all CONFIG OUTPUT

Can be stopped at any time. The same command goes on with the next training that is not finished;
an interrupted training starts again from its beginning. Do not run it twice at the same time.
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
import tomllib
from importlib.metadata import version
from pathlib import Path


def plan(config):
    """All (setup, seed) pairs. Seeds come first, so that a part of the runs is balanced."""
    return [(setup, seed) for seed in config["seeds"] for setup in config["setups"]]


def run_training(config_path, setup, seed, output):
    """Train in a new process, so that no run depends on the ones before it."""
    subprocess.run(
        [sys.executable, "-m", "unseen_red.train", str(config_path), "--setup", setup,
         "--seed", str(seed), "--output", str(output)], check=True)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def train_all(config_path, output, run=run_training):
    """Return the names of the trainings that failed. done.json marks a finished one."""
    config = tomllib.loads(config_path.read_text())
    machine = {
        "commit": git("rev-parse", "HEAD"),
        "changed_files": git("status", "--porcelain", "--untracked-files=no").splitlines(),
        "platform": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(),
        **{name: version(name) for name in ("torch", "stable-baselines3", "numpy")}}
    runs = [(setup, seed, output / f"{setup}_s{seed}") for setup, seed in plan(config)]
    todo = [r for r in runs if not (r[2] / "done.json").exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} trainings are finished", flush=True)
    failed, seconds = [], []
    for number, (setup, seed, folder) in enumerate(todo, 1):
        if folder.exists():
            print(f"{folder.name} was interrupted, starting it again", flush=True)
            shutil.rmtree(folder)
        print(f"--- {folder.name} ({number} of {len(todo)})", flush=True)
        start = time.perf_counter()
        try:
            run(config_path, setup, seed, folder)
        except subprocess.CalledProcessError:
            failed.append(folder.name)
            print(f"{folder.name} FAILED", flush=True)
            continue
        seconds.append(time.perf_counter() - start)
        (folder / "done.json").write_text(json.dumps(
            {"setup": setup, "seed": seed, "seconds": round(seconds[-1]), **machine}, indent=1))
        left = sum(seconds) / len(seconds) * (len(todo) - number) / 3600
        print(f"{seconds[-1] / 60:.0f} minutes, about {left:.1f} hours left", flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description="Train every setup with every seed.")
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    failed = train_all(args.config, args.output)
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)}. The same command tries them again.")
    print("ALL TRAININGS ARE FINISHED")


if __name__ == "__main__":
    main()
