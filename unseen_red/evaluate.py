"""Measure defenders against attackers: python -m unseen_red.evaluate CONFIG OUTPUT"""

import argparse
import csv
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from .attackers import RandomStartBLine
from .env import make_sim
from mini_CAGE.test_agent import Blue_sleep, Meander_minimal, React_restore_minimal


class RandomBlue:
    """Picks one of the 53 blue actions uniformly at random."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def get_action(self, observation):
        return self.rng.integers(53, size=(1, 1))


@lru_cache(maxsize=1)
def load_model(path):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    return PPO.load(path, device="cpu")


class ModelBlue:
    """A trained PPO model that always takes its most likely action."""

    def __init__(self, path):
        self.model = load_model(path)

    def get_action(self, observation):
        action, _ = self.model.predict(observation.astype(np.float32), deterministic=True)
        return action.reshape(1, 1)


# Every factory gets the seed of the episode; a new agent is made for each episode.
RED = {
    "b_line": lambda seed: RandomStartBLine(seed),
    "meander": lambda seed: Meander_minimal(),
}
BLUE = {
    "sleep": lambda seed: Blue_sleep(),
    "random": lambda seed: RandomBlue([seed, 1]),  # not the same numbers as red
    "react_restore": lambda seed: React_restore_minimal(),
}


def run_episode(red_name, blue_name, steps, seed):
    """Return the blue reward of every step. `blue_name` may be the path of a model."""
    red = RED[red_name](seed)
    blue = ModelBlue(blue_name) if blue_name.endswith(".zip") else BLUE[blue_name](seed)
    # MiniCAGE and Meander use the global generator. Seed it after loading the model,
    # because PPO.load seeds it too.
    np.random.seed(seed)
    sim = make_sim()
    state, _ = sim.reset()
    rewards = np.zeros(steps)
    for t in range(steps):
        state, reward, _, _ = sim.step(
            red_action=np.asarray(red.get_action(state["Red"])).astype(int),
            blue_action=np.asarray(blue.get_action(observation=state["Blue"])).astype(int))
        rewards[t] = reward["Blue"].item()
    return rewards


def evaluate(red_name, blue_name, episodes, lengths, seed):
    """Return one row of statistics per episode length.

    MiniCAGE does not know the episode length, so the score after 30 steps is the partial
    sum of the longest episode. Episode k has the same seed for every pair of agents.
    """
    seeds = np.random.SeedSequence(seed).generate_state(episodes)
    rewards = np.array(
        [run_episode(red_name, blue_name, max(lengths), int(s)) for s in seeds])
    rows = []
    for length in lengths:
        returns = rewards[:, :length].sum(axis=1)
        sd = returns.std(ddof=1)
        rows.append({
            "red": red_name, "blue": blue_name, "steps": length, "episodes": episodes,
            "seed": seed, "mean": round(returns.mean(), 2), "sd": round(sd, 2),
            "se": round(sd / np.sqrt(episodes), 2)})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Measure defenders against attackers.")
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())

    pairs = list(product(config["red"], config["blue"]))
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(evaluate, red, blue, config["episodes"], config["lengths"],
                            config["seed"]) for red, blue in pairs]
        rows = [row for job in jobs for row in job.result()]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("{red:8} {blue:14} {steps:4} steps  mean {mean:9.2f}  sd {sd:7.2f}  "
              "se {se:5.2f}".format(**row))


if __name__ == "__main__":
    main()
