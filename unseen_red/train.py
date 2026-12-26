"""Train one PPO defender: python -m unseen_red.train CONFIG --setup NAME --seed N --output DIR"""

import argparse
import json
import shutil
import time
import tomllib
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from .gym_env import UNSEEN, BlueEnv


class SaveAt(BaseCallback):
    """Saves the model as a training of only `steps` steps would have left it.

    PPO checks its step limit after the update that follows a rollout, so the model is saved when
    the next rollout starts. Learning rate and clip range are constant; with a schedule, the
    two trainings would differ.
    """

    def __init__(self, steps, path):
        super().__init__()
        self.steps, self.path = steps, path

    def _on_rollout_start(self):
        if self.num_timesteps >= self.steps and not self.path.exists():
            self.model.save(self.path)

    def _on_step(self):
        return True


def train(config, seed, output):
    """Train and save the model; reward and attacker of every episode go to *.monitor.csv.

    With `save_at` in the config, the model after that many steps is also saved.
    """
    if any(name in config["red"] for name in UNSEEN):
        raise ValueError(f"do not train against the unseen attackers {sorted(UNSEEN)}")
    save_at = config.get("save_at")
    if save_at is not None and save_at >= config["total_steps"]:
        raise ValueError("save_at must be smaller than total_steps")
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
        model.learn(config["total_steps"], callback=SaveAt(
            save_at, output / f"model_{save_at}.zip") if save_at else None)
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
