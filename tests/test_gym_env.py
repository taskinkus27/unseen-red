import random

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from unseen_red.cyborg import make_cyborg
from unseen_red.evaluate import run_episode
from unseen_red.gym_env import DECOYS, HOSTS, NUM_HOSTS, RED, BlueEnv
from unseen_red.train import train
from CybORG.Shared.Actions import Analyse, Remove, Restore, Sleep


def decoy(host):
    return 1 + NUM_HOSTS + HOSTS.index(host)


def restore(host):
    return 1 + 3 * NUM_HOSTS + HOSTS.index(host)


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
    """B_line takes over one of the four user hosts in its fourth turn."""
    env = BlueEnv("b_line", steps=100)
    env.reset(seed=0)
    targets = set()
    for _ in range(40):
        env.reset()
        for _ in range(4):
            env.step(0)
        targets.add(env.cyborg.get_last_action("Red").hostname)
    assert targets == {"User1", "User2", "User3", "User4"}


def test_mixed_env_draws_each_attacker_about_half_of_the_time():
    env = BlueEnv(["b_line", "meander"], steps=5)
    env.reset(seed=0)
    drawn = []
    for _ in range(400):
        _, info = env.reset()
        assert type(env.cyborg.environment_controller.agent_interfaces["Red"].agent) is (
            RED[info["red"]])
        drawn.append(info["red"])
    assert 160 < drawn.count("b_line") < 240


def test_mixed_env_plays_the_same_episodes_as_the_single_ones():
    """Earlier episodes, also of the other attacker, leave nothing behind."""
    actions = np.random.default_rng(3).integers(53, size=60)
    mixed = BlueEnv(["b_line", "meander"], steps=60)
    singles = {red: BlueEnv(red, steps=60) for red in mixed.names}
    seen = set()
    for seed in range(12):
        observations, rewards = play(mixed, seed, actions)
        seen.add(mixed.red)
        expected = play(singles[mixed.red], seed, actions)
        np.testing.assert_array_equal(observations, expected[0])
        np.testing.assert_array_equal(rewards, expected[1])
    assert seen == set(mixed.names)


@pytest.mark.parametrize("red", ["noisy_b_line", ["b_line", "noisy_meander"]])
def test_training_refuses_the_unseen_attacker(red, tmp_path):
    with pytest.raises(ValueError, match="unseen"):
        train({"red": red}, 0, tmp_path)


def test_training_logs_the_attacker_of_every_episode(tmp_path):
    config = {
        "red": ["b_line", "meander"], "steps": 10, "total_steps": 400, "n_envs": 1,
        "normalize_reward": True, "ppo": {"n_steps": 200, "gamma": 0.99}}
    train(config, 0, tmp_path)
    header, *rows = (tmp_path / "0.monitor.csv").read_text().splitlines()[1:]
    column = header.split(",").index("red")
    assert {row.split(",")[column] for row in rows} == {"b_line", "meander"}


def test_hosts_have_the_order_of_the_cyborg_table():
    env = BlueEnv("b_line", steps=10)
    env.reset(seed=0)
    assert tuple(env.table.info) == HOSTS


def test_every_action_reaches_cyborg_as_the_right_action():
    env = BlueEnv("b_line", steps=100)
    for action in range(env.action_space.n):
        env.reset(seed=0)
        env.step(action)
        sent = env.cyborg.get_last_action("Blue")
        kind, host = divmod(action - 1, NUM_HOSTS)
        host = HOSTS[host]
        if action == 0 or (kind == 1 and not DECOYS[host]):
            assert type(sent) is Sleep
        else:
            expected = Analyse, (DECOYS[host] or [None])[0], Remove, Restore
            assert type(sent) is expected[kind]
            assert sent.hostname == host


@pytest.mark.parametrize("host", HOSTS)
def test_decoys_are_placed_in_order_and_counted(host):
    env = BlueEnv("b_line", steps=100)
    obs, _ = env.reset(seed=0)
    left = 5 * NUM_HOSTS + HOSTS.index(host)
    assert obs[left] == len(DECOYS[host])
    for i, expected in enumerate(DECOYS[host]):
        obs, *_ = env.step(decoy(host))
        assert type(env.cyborg.get_last_action("Blue")) is expected
        assert env.cyborg.get_observation("Blue")["success"] == True  # noqa: E712
        assert obs[left] == len(DECOYS[host]) - i - 1
    obs, *_ = env.step(decoy(host))
    assert type(env.cyborg.get_last_action("Blue")) is Sleep
    assert obs[left] == 0
    obs, *_ = env.step(restore(host))
    assert obs[left] == len(DECOYS[host])
    if DECOYS[host]:  # the first decoy can really be placed again
        env.step(decoy(host))
        assert env.cyborg.get_observation("Blue")["success"] == True  # noqa: E712


def test_scan_memory_marks_this_turn_and_earlier_turns():
    env = BlueEnv("meander", steps=100)
    observations, _ = play(env, 0, [0] * 60)
    active = observations[:, :4 * NUM_HOSTS].reshape(-1, NUM_HOSTS, 4)[:, :, 0] == 1
    scans = observations[:, 4 * NUM_HOSTS:5 * NUM_HOSTS]
    before = np.cumsum(active, axis=0) - active > 0
    np.testing.assert_array_equal(scans, np.where(active, 2, before))
    assert {0, 1, 2} == set(scans.ravel())


@pytest.mark.parametrize("red", RED)
def test_rewards_are_those_of_cyborg(red):
    actions = np.random.default_rng(2).integers(53, size=60)
    env = BlueEnv(red, steps=60)
    env.reset(seed=4)
    rewards, sent = [], []
    for action in actions:
        rewards.append(env.step(action)[1])
        sent.append(env.cyborg.get_last_action("Blue"))
    cyborg = make_cyborg(RED[red])
    random.seed(4)
    np.random.seed(4)
    cyborg.reset()
    assert rewards == [cyborg.step(agent="Blue", action=a).reward for a in sent]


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
    env = BlueEnv("meander", steps=50)
    rewards = run_episode(env, str(tmp_path / "model.zip"), seed=5)

    obs, _ = env.reset(seed=5)
    expected = []
    for _ in range(50):
        obs, reward, _, _, _ = env.step(model.predict(obs, deterministic=True)[0])
        expected.append(reward)
    np.testing.assert_array_equal(rewards, expected)
