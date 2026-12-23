"""The one MiniCAGE configuration of the study, and helpers to read it."""

import numpy as np
from mini_CAGE.minimal import HOSTS, SimplifiedCAGE

NUM_HOSTS = len(HOSTS)
USER0 = HOSTS.index("user0")
OPSERV = HOSTS.index("opserv")
FIRST_RESTORE = 1 + 3 * NUM_HOSTS  # blue actions: sleep, then analyse/decoy/remove/restore

ACTIVITY = {(0, 0): "-", (1, 0): "scan", (1, 1): "exploit"}
ACCESS = {(0, 0): "-", (0, 1): "user", (1, 0): "unknown", (1, 1): "admin"}


def make_sim():
    """One environment with the known CAGE 2 bugs removed.

    `remove_bugs=True` changes a list shared by the whole MiniCAGE module, so do not mix it
    with `remove_bugs=False` in one process. For `num_envs`, see tests/test_minicage.py.
    """
    return SimplifiedCAGE(num_envs=1, remove_bugs=True)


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
