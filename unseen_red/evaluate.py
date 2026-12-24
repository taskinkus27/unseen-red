"""Measure defenders against attackers: python -m unseen_red.evaluate CONFIG OUTPUT"""

import argparse
import csv
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from .gym_env import HOSTS, NUM_ACTIONS, NUM_HOSTS, BlueEnv


class SleepBlue:
    def get_action(self, observation):
        return 0


class RandomBlue:
    """Picks one of the blue actions uniformly at random."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def get_action(self, observation):
        return int(self.rng.integers(NUM_ACTIONS))


class ReactRestoreBlue:
    """Restores every host on which it has seen an intruder, one host per turn.

    The rule of MiniCAGE's React_restore_minimal. Not CybORG's BlueReactRestoreAgent, which
    ignores what it sees in the turns in which it restores. User0 is left out: it is red's
    permanent foothold, so restoring it only costs 1.
    """

    def __init__(self):
        self.to_restore = np.zeros(NUM_HOSTS, dtype=bool)

    def get_action(self, observation):
        self.to_restore |= observation[:4 * NUM_HOSTS].reshape(NUM_HOSTS, 4)[:, 3] == 1
        self.to_restore[HOSTS.index("User0")] = False
        if not self.to_restore.any():
            return 0
        host = int(self.to_restore.argmax())
        self.to_restore[host] = False
        return 1 + 3 * NUM_HOSTS + host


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
        return int(self.model.predict(observation, deterministic=True)[0])


# Every factory gets the seed of the episode; a new agent is made for each episode.
BLUE = {
    "sleep": lambda seed: SleepBlue(),
    "random": lambda seed: RandomBlue([seed, 1]),  # not the same numbers as red
    "react_restore": lambda seed: ReactRestoreBlue(),
}


def run_episode(env, blue_name, seed):
    """Return the blue reward of every step. `blue_name` may be the path of a model."""
    blue = ModelBlue(blue_name) if blue_name.endswith(".zip") else BLUE[blue_name](seed)
    # reset seeds the global generators; do it after loading the model, which seeds them too
    observation, _ = env.reset(seed=seed)
    rewards, done = [], False
    while not done:
        observation, reward, _, done, _ = env.step(blue.get_action(observation))
        rewards.append(reward)
    return np.array(rewards)


def evaluate(red_name, blue_name, episodes, lengths, seed):
    """Return one row of statistics per episode length.

    The simulator does not know the episode length, so the score after 30 steps is the partial
    sum of the longest episode. Episode k has the same seed for every pair of agents.
    `opserv` is the share of episodes in which red got onto the critical server.
    """
    seeds = np.random.SeedSequence(seed).generate_state(episodes)
    env = BlueEnv(red_name, max(lengths))
    rewards, opserv_steps = [], []
    for s in seeds:
        rewards.append(run_episode(env, blue_name, int(s)))
        opserv_steps.append(env.opserv_step)
    rewards, opserv_steps = np.array(rewards), np.array(opserv_steps)
    rows = []
    for length in lengths:
        returns = rewards[:, :length].sum(axis=1)
        sd = returns.std(ddof=1)
        rows.append({
            "red": red_name, "blue": blue_name, "steps": length, "episodes": episodes,
            "seed": seed, "mean": round(returns.mean(), 2), "sd": round(sd, 2),
            "se": round(sd / np.sqrt(episodes), 2), "median": round(np.median(returns), 2),
            "opserv": round((opserv_steps <= length).mean(), 3)})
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
              "se {se:5.2f}  median {median:9.2f}  opserv {opserv:.3f}".format(**row))


if __name__ == "__main__":
    main()
