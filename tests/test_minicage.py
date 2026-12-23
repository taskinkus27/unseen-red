"""Known problems of the pinned MiniCAGE version and the corrections in unseen_red.env."""

import numpy as np
import pytest

from unseen_red.attackers import RandomStartBLine
from unseen_red.env import make_sim
from mini_CAGE.minimal import HOSTS, SimplifiedCAGE


def defender_host_after_remove(num_envs):
    """State of the undiscovered host `def` in environment 0 after blue removes it."""
    env = SimplifiedCAGE(num_envs=num_envs)
    env.reset()
    red = np.zeros((num_envs, 1), dtype=int)
    blue = np.zeros((num_envs, 1), dtype=int)
    names = env.action_mapping
    if num_envs == 2:  # environment 1: red discovers the user subnet
        red[1] = names["Red"].index("remote_sub2")
        env.step(red_action=red, blue_action=blue)
        red[1] = 0
        blue[1] = names["Blue"].index("remove_user2")
    blue[0] = names["Blue"].index("remove_def")
    env.step(red_action=red, blue_action=blue)
    return env.state[0].reshape(-1, 3)[HOSTS.index("def")].tolist()


def test_one_environment_is_correct_but_two_leak():
    """If this fails after an update of MiniCAGE, num_envs > 1 may be usable again."""
    assert defender_host_after_remove(num_envs=1) == [-1, -1, -1]
    assert defender_host_after_remove(num_envs=2) == [0, 0, 0]


# red owns user4 as admin
OWN_USER4 = ["remote_sub2", "network_user4"] + ["exploit_user4"] * 8 + ["escalate_user4"]


def play(sim, turns):
    """Play (red, blue) action names and return {host: [scanned, user, admin]}."""
    np.random.seed(0)
    sim.reset()
    names = sim.action_mapping
    for red, blue in turns:
        sim.step(red_action=np.array([[names["Red"].index(red)]]),
                 blue_action=np.array([[names["Blue"].index(blue)]]))
    return dict(zip(HOSTS, sim.state[0].reshape(-1, 3).tolist()))


def original_sim():
    return SimplifiedCAGE(num_envs=1, remove_bugs=True)


@pytest.mark.parametrize("prepare, blue", [
    (["remote_sub2"], "remove_user4"),
    (OWN_USER4, "restore_user4")])
def test_blue_action_on_one_host_does_not_undo_red_on_another(prepare, blue):
    turns = [(red, "sleep") for red in prepare] + [("network_user2", blue)]
    assert play(make_sim(), turns)["user2"] == [1, 0, 0]
    assert play(original_sim(), turns)["user2"] == [0, 0, 0]  # the error that is corrected


def test_restore_still_resets_its_own_host():
    turns = [(red, "sleep") for red in OWN_USER4]
    assert play(make_sim(), turns)["user4"] == [1, 0, 1]
    assert play(make_sim(), turns + [("sleep", "restore_user4")])["user4"] == [1, 0, 0]


def test_remove_needs_user_access_from_an_earlier_turn():
    turns = [(red, "sleep") for red in OWN_USER4[:-1]]
    assert play(make_sim(), turns)["user4"] == [1, 1, 0]
    assert play(make_sim(), turns + [("sleep", "remove_user4")])["user4"] == [1, 0, 0]
    # too late: red becomes admin in the same turn
    assert play(make_sim(), turns + [("escalate_user4", "remove_user4")])["user4"] == [1, 0, 1]

    # too early: the exploit succeeds in the same turn
    first = next(n for n in range(3, 11)
                 if play(make_sim(), turns[:n])["user4"] == [1, 1, 0])
    same_turn = turns[:first - 1] + [("exploit_user4", "remove_user4")]
    assert play(make_sim(), same_turn)["user4"] == [1, 1, 0]


def test_removing_one_host_forever_does_not_stop_b_line():
    """An early PPO agent found this trick; in CybORG it does not work either."""
    remove_user4 = make_sim().action_mapping["Blue"].index("remove_user4")

    def reaches_enterprise(sim, seed):
        np.random.seed(seed)
        state, _ = sim.reset()
        red = RandomStartBLine(seed)
        for _ in range(20):
            state, _, _, _ = sim.step(
                red_action=red.get_action(state["Red"]), blue_action=np.array([[remove_user4]]))
        return (sim.state[0].reshape(-1, 3)[1:4, 1:] > 0).any()

    assert all(reaches_enterprise(make_sim(), seed) for seed in range(20))
    assert not any(reaches_enterprise(original_sim(), seed) for seed in range(20))
