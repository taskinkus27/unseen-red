import numpy as np
import pytest

from unseen_red import behaviour
from unseen_red.behaviour import (
    ENT0, FIRST_REMOVE, FIRST_RESTORE, OPSERV, USERS, ChangedBlue, play, summarise)
from unseen_red.evaluate import BLUE, run_episode
from unseen_red.gym_env import NUM_HOSTS, RED, BlueEnv


@pytest.mark.parametrize("red", RED)
@pytest.mark.parametrize("blue", BLUE)
def test_the_costs_by_source_add_up_to_the_reward(red, blue):
    env = BlueEnv(red, steps=60)
    episodes = [play(env, BLUE[blue](seed), seed) for seed in range(8)]
    for seed, episode in enumerate(episodes):
        np.testing.assert_array_equal(episode["reward"], run_episode(env, blue, seed))
    row = summarise(episodes, familiar_tables=set())
    assert row["mismatches"] == 0
    assert row["familiar"] == 0
    costs = sum(value for key, value in row.items() if key.startswith("cost_"))
    assert costs == pytest.approx(-row["mean"], abs=0.05)


def test_an_uncharged_impact_is_a_mismatch():
    episode = play(BlueEnv("b_line", steps=40), BLUE["sleep"](0), 0)
    assert episode["down"].any()
    episode["reward"][episode["down"]] += 10
    assert summarise([episode], set())["mismatches"] == episode["down"].sum()


def test_an_abandoned_critical_server_is_counted():
    episode = play(BlueEnv("b_line", steps=40), BLUE["sleep"](0), 0)
    row = summarise([episode], set(episode["table"]))
    assert (row["opserv_episodes"], row["opserv_abandoned"], row["familiar"]) == (1, 1, 1)
    episode["action"][-1] = FIRST_RESTORE + OPSERV
    assert summarise([episode], set())["opserv_abandoned"] == 0


class Recorder:
    """Stands in for a model: always the same action, remembers what it was shown."""

    def __init__(self, action):
        self.action = action

    def get_action(self, observation):
        self.shown = observation
        return self.action


def changed(monkeypatch, change, action=0):
    monkeypatch.setattr(behaviour, "ModelBlue", lambda path: Recorder(action))
    return ChangedBlue("", change)


def observe(*hosts):
    observation = np.zeros(6 * NUM_HOSTS, dtype=np.float32)
    for host in hosts:
        observation[4 * host:4 * host + 4] = 1
        observation[4 * NUM_HOSTS + host] = 2
    return observation


def test_restore_rules(monkeypatch):
    user, everything = USERS[1], observe(USERS[1], ENT0, OPSERV)
    assert changed(monkeypatch, "").get_action(everything) == 0
    assert changed(monkeypatch, "restore_users").get_action(observe()) == 0
    assert changed(monkeypatch, "restore_users").get_action(everything) == FIRST_RESTORE + user
    # the model already treats a server with an intruder
    treats = FIRST_REMOVE + ENT0
    assert changed(monkeypatch, "restore_users", treats).get_action(everything) == treats
    assert changed(monkeypatch, "restore_users", treats).get_action(
        observe(user)) == FIRST_RESTORE + user
    for change in ("restore_opserv", "restore_both"):
        assert changed(monkeypatch, change).get_action(everything) == FIRST_RESTORE + OPSERV
    assert changed(monkeypatch, "restore_opserv").get_action(observe(user)) == 0


def test_hide_users_shows_one_user_host_until_it_is_free(monkeypatch):
    blue = changed(monkeypatch, "hide_users", action=5)
    first, second = USERS[2], USERS[0]
    for hosts, visible in (((first, ENT0), (first, ENT0)),
                           ((first, second, ENT0), (first, ENT0)),
                           ((second, ENT0), (second, ENT0))):
        original = observe(*hosts)
        given = original.copy()
        assert blue.get_action(given) == 5
        np.testing.assert_array_equal(blue.model.shown, observe(*visible))
        np.testing.assert_array_equal(given, original)
