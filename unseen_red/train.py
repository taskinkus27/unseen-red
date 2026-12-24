"""Train one PPO defender: python -m unseen_red.train CONFIG --setup NAME --seed N --output DIR"""

import argparse
import json
import shutil
import time
import tomllib
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from .gym_env import UNSEEN, BlueEnv


def train(config, seed, output):
    """Train and save the model; reward and attacker of every episode go to *.monitor.csv."""
    if any(name in config["red"] for name in UNSEEN):
        raise ValueError(f"do not train against the unseen attackers {sorted(UNSEEN)}")
    torch.set_num_threads(1)  # the network is small; more threads only add overhead
    env = make_vec_env(
        BlueEnv, n_envs=config["n_envs"], seed=seed, monitor_dir=str(output),
        monitor_kwargs={"info_keywords": ("red",)},
        env_kwargs={"red": config["red"], "steps": config["steps"]},
        vec_env_cls=SubprocVecEnv)
    if config["normalize_reward"]:
        # only scales the training signal; the monitor files keep the real reward
        env = VecNormalize(env, norm_obs=False, norm_reward=True,
                           gamma=config["ppo"]["gamma"])
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", **config["ppo"])
    try:
        model.learn(config["total_steps"])
    finally:
        env.close()
    model.save(output / "model.zip")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train one PPO defender.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--setup", required=True, help="a name from [setups] in the config")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = tomllib.loads(args.config.read_text())
    config["red"] = config["setups"][args.setup]
    args.output.mkdir(parents=True, exist_ok=False)  # never overwrite a run
    shutil.copy(args.config, args.output / "config.toml")
    (args.output / "run.json").write_text(json.dumps({"setup": args.setup, "seed": args.seed}))
    start = time.perf_counter()
    model = train(config, args.seed, args.output)
    seconds = time.perf_counter() - start
    print(f"{model.num_timesteps} steps in {seconds:.0f} s "
          f"({model.num_timesteps / seconds:.0f} steps/s)")


if __name__ == "__main__":
    main()
