"""Scripted red agents used in the study."""

import numpy as np
from mini_CAGE.minimal import CONNECTED_HOSTS, HOSTS
from mini_CAGE.test_agent import B_line_minimal

USER_HOSTS = [HOSTS.index(f"user{i}") for i in range(1, 5)]
ENT2 = HOSTS.index("ent2")
OPSERV = HOSTS.index("opserv")
IMPACT_OPSERV = 50


class RandomStartBLine(B_line_minimal):
    """B_line that enters through a random user host in every episode.

    MiniCAGE's B_line always starts at user1. The original CybORG agent picks one of the
    four user hosts at random and keeps it for the whole episode; the choice also decides
    which enterprise host comes next. The rest of the attack is unchanged.

    Call `reset()` before every episode. The agent has its own random generator, so its
    choices do not depend on the random numbers MiniCAGE draws from the global one.

    Works with one environment only: with `num_envs` > 1, MiniCAGE's remove and restore
    actions leak between environments (see tests/test_minicage.py).
    """

    def __init__(self, seed=None):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.start_host = int(self.rng.choice(USER_HOSTS))

    def get_action(self, observation, *args, **kwargs):
        """The steps of B_line_minimal.get_action with a variable user/enterprise host."""
        observation = np.atleast_2d(observation)
        if len(observation) != 1:
            raise ValueError("RandomStartBLine works with num_envs=1 only")
        host_info = observation[:, 1:].reshape(1, -1, 3)
        enterprise = HOSTS.index(CONNECTED_HOSTS[self.start_host])
        actions = np.zeros(1)
        chosen = np.zeros(1)

        def scan_subnet(subnet, host):
            return self._scan_subnet(
                subnet_idx=subnet, host_idx=host, host_info=host_info,
                actions=actions, action_selected=chosen)

        def attack_host(host):
            return self._check_host(
                host_index=host, action_selected=chosen,
                actions=actions, host_info=host_info)

        actions, chosen = scan_subnet(subnet=2, host=self.start_host)
        actions, chosen = attack_host(self.start_host)
        actions, chosen = attack_host(enterprise)
        actions, chosen = scan_subnet(subnet=0, host=0)
        actions, chosen = attack_host(ENT2)
        actions, chosen = attack_host(OPSERV)
        if not chosen[0]:
            actions[0] = IMPACT_OPSERV
        return actions.reshape(1, 1).astype(int)
