"""Known problem of the pinned MiniCAGE version that the study has to work around."""

import numpy as np

import unseen_red  # noqa: F401  (makes mini_CAGE importable)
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
