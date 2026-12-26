import json
import subprocess
import tomllib
from pathlib import Path

import pytest
import torch
from stable_baselines3 import PPO

from unseen_red.gym_env import UNSEEN
from unseen_red.train import train
from unseen_red.train_all import plan, train_all

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "configs" / "study2.toml"
SMALL = {
    "red": ["b_line", "meander"], "steps": 20, "n_envs": 2, "normalize_reward": True,
    "ppo": {"n_steps": 64, "batch_size": 32, "n_epochs": 2, "gamma": 0.99}}


def same_weights(a, b):
    a, b = a.policy.state_dict(), b.policy.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


def test_model_saved_on_the_way_equals_a_shorter_training(tmp_path):
    # 300 steps are not a multiple of the 128 steps of one rollout, as in the study
    (tmp_path / "short").mkdir()
    (tmp_path / "long").mkdir()
    short = train(SMALL | {"total_steps": 300}, 7, tmp_path / "short")
    long = train(SMALL | {"total_steps": 600, "save_at": 300}, 7, tmp_path / "long")
    saved = PPO.load(tmp_path / "long" / "model_300.zip", device="cpu")
    assert saved.num_timesteps == short.num_timesteps == 384
    assert same_weights(saved, short)
    assert not same_weights(saved, long)


def test_saving_on_the_way_does_not_change_the_training(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = train(SMALL | {"total_steps": 600}, 7, tmp_path / "a")
    saving = train(SMALL | {"total_steps": 600, "save_at": 300}, 7, tmp_path / "b")
    assert same_weights(plain, saving)


def test_save_at_must_lie_inside_the_training(tmp_path):
    with pytest.raises(ValueError, match="save_at"):
        train(SMALL | {"total_steps": 300, "save_at": 300}, 7, tmp_path)


def test_study_differs_from_the_first_one_only_in_budget_and_seeds():
    first = tomllib.loads((ROOT / "configs" / "ppo.toml").read_text())
    study = tomllib.loads(STUDY.read_text())
    assert study.pop("seeds") == list(range(600, 2501, 100))
    assert (study.pop("total_steps"), study.pop("save_at")) == (2_000_000, 1_000_000)
    assert first.pop("total_steps") == 1_000_000
    assert study == first
    assert not any(red in UNSEEN for reds in study["setups"].values() for red in reds)


def test_plan_has_every_pair_once_and_is_balanced():
    runs = plan(tomllib.loads(STUDY.read_text()))
    assert len(runs) == len(set(runs)) == 60
    assert {setup for setup, _ in runs[:3]} == {"b_line", "meander", "mixed"}


def fake_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('seeds = [1, 2]\n[setups]\na = ["b_line"]\nb = ["meander"]\n')
    return path


def test_train_all_goes_on_after_an_interruption(tmp_path):
    config, output, started = fake_config(tmp_path), tmp_path / "runs", []

    def run(config_path, setup, seed, folder):
        started.append(folder.name)
        folder.mkdir(parents=True)  # fails if an unfinished run was not cleared away
        if len(started) == 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_all(config, output, run)
    assert train_all(config, output, run) == []
    assert started == ["a_s1", "b_s1", "a_s2", "a_s2", "b_s2"]
    assert train_all(config, output, run) == []
    assert len(started) == 5
    assert json.loads((output / "a_s2" / "done.json").read_text())["seed"] == 2


def test_train_all_reports_a_failure_and_tries_it_again(tmp_path):
    config, output, broken = fake_config(tmp_path), tmp_path / "runs", {"b_s1"}

    def run(config_path, setup, seed, folder):
        folder.mkdir(parents=True)
        if folder.name in broken:
            raise subprocess.CalledProcessError(1, "train")

    assert train_all(config, output, run) == ["b_s1"]
    broken.clear()
    assert train_all(config, output, run) == []
    assert (output / "b_s1" / "done.json").exists()
