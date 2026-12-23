"""The one MiniCAGE configuration of the study, and helpers to read it."""

import numpy as np
from mini_CAGE import minimal
from mini_CAGE.minimal import HOSTS, SimplifiedCAGE

NUM_HOSTS = len(HOSTS)
USER0 = HOSTS.index("user0")
OPSERV = HOSTS.index("opserv")
# blue actions: sleep, then analyse/decoy/remove/restore for every host
FIRST_REMOVE = 1 + 2 * NUM_HOSTS
FIRST_RESTORE = 1 + 3 * NUM_HOSTS

ACTIVITY = {(0, 0): "-", (1, 0): "scan", (1, 1): "exploit"}
ACCESS = {(0, 0): "-", (0, 1): "user", (1, 0): "unknown", (1, 1): "admin"}


_original_update_blue = minimal.update_blue


def _fixed_update_blue(state, updated_state, action, *args, **kwargs):
    """MiniCAGE's update_blue without two errors in remove and restore.

    `state` is the network before red's move of this turn, `updated_state` after it.

    1. The original writes `state` back, so a remove or restore on one host also undoes
       what red did in this turn on any other host. It gets `updated_state` twice here.
    2. The original remove also stops an exploit of the same turn. In CybORG, remove stops
       only processes that were seen before, so red must have had user access already.
    """
    next_state, *rest = _original_update_blue(
        state=updated_state, updated_state=updated_state, action=action, *args, **kwargs)
    action = action.item()
    if FIRST_REMOVE <= action < FIRST_RESTORE:
        had_user_access = state.reshape(NUM_HOSTS, 3)[action - FIRST_REMOVE, 1] == 1
        if not had_user_access:
            next_state = updated_state.copy()
            rest[3] = -np.ones((1, 1))  # success
    return (next_state, *rest)


class FixedCAGE(SimplifiedCAGE):
    """MiniCAGE for one environment, with the corrected blue update."""

    def _process_actions(self, *args, **kwargs):
        # the original looks update_blue up in its module; put it back for other users
        minimal.update_blue = _fixed_update_blue
        try:
            return super()._process_actions(*args, **kwargs)
        finally:
            minimal.update_blue = _original_update_blue


def make_sim():
    """One environment with the known CAGE 2 bugs and two MiniCAGE bugs removed.

    `remove_bugs=True` changes a list shared by the whole MiniCAGE module, so do not mix it
    with `remove_bugs=False` in one process. For `num_envs`, see tests/test_minicage.py.
    """
    return FixedCAGE(num_envs=1, remove_bugs=True)


def describe_observation(blue_obs):
    """What blue sees: {host: (activity, access, scan memory, decoys left)}."""
    blue_obs = np.asarray(blue_obs).reshape(-1).astype(int)
    flags = blue_obs[:4 * NUM_HOSTS].reshape(NUM_HOSTS, 4)
    scans = blue_obs[4 * NUM_HOSTS:5 * NUM_HOSTS]
    decoys = blue_obs[5 * NUM_HOSTS:]
    return {
        host: (ACTIVITY[tuple(flags[i, :2])], ACCESS[tuple(flags[i, 2:])],
               int(scans[i]), int(decoys[i]))
        for i, host in enumerate(HOSTS)}


def red_access(sim):
    """The true access of red: {host: "user" or "admin"}, without the start host user0."""
    state = sim.state[0].reshape(NUM_HOSTS, 3)
    return {host: "admin" if state[i, 2] > 0 else "user"
            for i, host in enumerate(HOSTS)
            if i != USER0 and (state[i, 1:] > 0).any()}


def cost_by_source(sim, blue_action):
    """Split the blue reward of the last step into its sources (all values negative)."""
    costs = {}
    for host, access in red_access(sim).items():
        i = HOSTS.index(host)
        # user access costs only when it came from an exploit that CAGE 2 rewards
        exploit = int(sim.host_exploits[0, i])
        if access == "admin" or sim.exploit_rewards[0, i, exploit]:
            costs[host] = -0.1 if sim.host_priority[0, i] == 1 else -1.0
    if sim.impacted[0, OPSERV]:
        costs["impact on opserv"] = -10.0
    if blue_action >= FIRST_RESTORE and blue_action != FIRST_RESTORE + USER0:
        costs["restore"] = -1.0
    return costs
