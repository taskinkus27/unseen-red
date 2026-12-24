import random

import numpy as np
import pytest

from unseen_red.evaluate import BLUE, RandomBlue, ReactRestoreBlue, evaluate, run_episode
from unseen_red.gym_env import HOSTS, NUM_HOSTS, RED, BlueEnv


@pytest.mark.parametrize("red", RED)
@pytest.mark.parametrize("blue", BLUE)
def test_episode_depends_only_on_its_seed(red, blue):
    env = BlueEnv(red, steps=60)
    first = run_episode(env, blue, seed=1)
    others = [run_episode(env, blue, seed=s) for s in range(2, 22)]
    random.seed(99)
    np.random.seed(99)
    np.testing.assert_array_equal(run_episode(env, blue, seed=1), first)
    np.testing.assert_array_equal(run_episode(BlueEnv(red, steps=60), blue, seed=1), first)
    # B_line against a sleeping defender never fails, so every episode costs the same
    differs = any((other != first).any() for other in others)
    assert differs != ((red, blue) == ("b_line", "sleep"))


def test_shorter_episode_is_the_start_of_the_longer_one():
    long = run_episode(BlueEnv("meander", 100), "react_restore", seed=3)
    np.testing.assert_array_equal(
        run_episode(BlueEnv("meander", 30), "react_restore", seed=3), long[:30])


def test_statistics():
    rows = evaluate("b_line", "random", episodes=5, lengths=[10, 40], seed=7)
    seeds = np.random.SeedSequence(7).generate_state(5)
    env = BlueEnv("b_line", 40)
    returns, opserv_steps = [], []
    for s in seeds:
        returns.append(run_episode(env, "random", int(s)).sum())
        opserv_steps.append(env.opserv_step)
    assert [row["steps"] for row in rows] == [10, 40]
    assert rows[1]["mean"] == pytest.approx(np.mean(returns), abs=0.01)
    assert rows[1]["sd"] == pytest.approx(np.std(returns, ddof=1), abs=0.01)
    assert rows[1]["se"] == pytest.approx(np.std(returns, ddof=1) / 5**0.5, abs=0.01)
    assert rows[1]["median"] == pytest.approx(np.median(returns), abs=0.01)
    assert [row["opserv"] for row in rows] == [
        np.mean([step <= length for step in opserv_steps]) for length in (10, 40)]


def test_opserv_step_is_when_red_gets_onto_the_critical_server():
    env = BlueEnv("b_line", steps=40)
    rewards = run_episode(env, "sleep", seed=1)
    reached = env.opserv_step
    assert rewards.min() <= -10  # the impact on the critical server
    assert 1 < reached <= 1 + rewards.argmin()  # red needs a session there first
    env.reset(seed=1)
    assert env.opserv_step == np.inf


def test_random_defender_uses_every_action():
    agent = RandomBlue(0)
    assert {agent.get_action(None) for _ in range(2000)} == set(range(53))


def test_react_restore_restores_every_seen_intruder_once():
    observation = np.zeros(6 * NUM_HOSTS)
    access = observation[:4 * NUM_HOSTS].reshape(NUM_HOSTS, 4)[:, 2:]
    access[HOSTS.index("User1")] = 0, 1  # user access
    access[HOSTS.index("Enterprise0")] = 1, 1  # privileged access
    access[HOSTS.index("User2")] = 1, 0  # unknown
    access[HOSTS.index("User0")] = 0, 1  # red cannot be driven out of here
    agent, quiet = ReactRestoreBlue(), np.zeros(6 * NUM_HOSTS)
    first_restore = 1 + 3 * NUM_HOSTS
    assert [agent.get_action(o) for o in (observation, quiet, quiet)] == [
        first_restore + HOSTS.index("Enterprise0"), first_restore + HOSTS.index("User1"), 0]
