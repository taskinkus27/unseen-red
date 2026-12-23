import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from unseen_red.evaluate import RED, run_episode
from unseen_red.gym_env import BlueEnv
from unseen_red.train import train


def play(env, seed, actions):
    observations, rewards = [env.reset(seed=seed)[0]], []
    for action in actions:
        obs, reward, _, _, _ = env.step(action)
        observations.append(obs)
        rewards.append(reward)
    return np.array(observations), np.array(rewards)


@pytest.mark.parametrize("red", RED)
def test_follows_the_gymnasium_interface(red):
    check_env(BlueEnv(red, steps=100))


@pytest.mark.parametrize("red", RED)
def test_observations_and_rewards_stay_in_range(red):
    env = BlueEnv(red, steps=100)
    actions = np.random.default_rng(0).integers(env.action_space.n, size=100)
    for seed in range(10):
        observations, rewards = play(env, seed, actions)
        assert all(env.observation_space.contains(obs) for obs in observations)
        assert (rewards <= 0).all()


def test_episode_ends_by_time_limit():
    env = BlueEnv("b_line", steps=30)
    env.reset(seed=0)
    ends = [env.step(0)[2:4] for _ in range(30)]
    assert ends == [(False, False)] * 29 + [(False, True)]


@pytest.mark.parametrize("red", RED)
def test_same_seed_gives_the_same_episode(red):
    actions = np.random.default_rng(1).integers(53, size=100)
    env = BlueEnv(red, steps=100)
    first = play(env, 1, actions)
    again = play(env, 1, actions)
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
    assert (play(env, 2, actions)[0] != first[0]).any()


def test_new_episodes_differ_without_a_new_seed():
    env = BlueEnv("b_line", steps=100)
    env.reset(seed=0)
    starts = set()
    for _ in range(40):
        env.reset()
        starts.add(env.red.start_host)
    assert len(starts) == 4


def test_training_is_repeatable(tmp_path):
    config = {
        "red": "b_line", "steps": 20, "total_steps": 128, "n_envs": 2,
        "normalize_reward": True,
        "ppo": {"n_steps": 32, "batch_size": 32, "n_epochs": 2, "gamma": 0.99}}

    def weights(name, seed):
        (tmp_path / name).mkdir()
        model = train(config, seed, tmp_path / name)
        return np.concatenate([p.detach().numpy().ravel() for p in model.policy.parameters()])

    first = weights("a", 0)
    np.testing.assert_array_equal(weights("b", 0), first)
    assert (weights("c", 1) != first).any()


def test_saved_model_scores_the_same_in_evaluate_and_in_the_gym_env(tmp_path):
    config = {
        "red": "meander", "steps": 20, "total_steps": 64, "n_envs": 1,
        "normalize_reward": False, "ppo": {"n_steps": 64, "gamma": 0.99}}
    model = train(config, 0, tmp_path)
    rewards = run_episode("meander", str(tmp_path / "model.zip"), steps=50, seed=5)

    # seed first, then build and reset, to draw the random numbers in the same order
    np.random.seed(5)
    env = BlueEnv("meander", steps=50)
    obs, _ = env.reset()
    expected = []
    for _ in range(50):
        obs, reward, _, _, _ = env.step(model.predict(obs, deterministic=True)[0])
        expected.append(reward)
    np.testing.assert_array_equal(rewards, expected)
