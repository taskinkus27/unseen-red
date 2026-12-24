"""An unseen attacker with a plan of its own: CybORG's HeuristicRed, made to last an episode."""

import random

from CybORG.Agents import HeuristicRed
from CybORG.Shared.Actions import DiscoverNetworkServices, DiscoverRemoteSystems

DONE = 3  # HeuristicRed's status of a host that it has taken over or given up


class Heuristic(HeuristicRed):
    """Takes over one random host completely before it chooses the next one.

    B_line follows one path to the critical server and Meander works on all known hosts step by
    step. HeuristicRed goes deep instead: scan, exploit, escalate, next host. It attacks a host
    again when it loses it during this work, and it gives a host up when an exploit fails.

    The plan is CybORG's, with three added rules. The original stops with an error in the first
    two situations. In the third it repeats failing moves on the critical server without end, for
    example when it has lost the way there, and is then harmless:
    - after a failed scan it gives up the target, as the original does after a failed exploit;
    - when no target is left it starts over with all hosts and with the subnets it gave up;
    - after a failed exploit it gives up the critical server like any other host.
    """

    def __init__(self):
        super().__init__()
        self.failed_subnets = set()

    def get_action(self, observation, action_space):
        return super().get_action(observation)

    def _process_last_action_failure(self):
        action = self.last_action
        if isinstance(action, DiscoverRemoteSystems):
            self.unexplored_subnets.remove(action.subnet)
            self.failed_subnets.add(action.subnet)
        elif isinstance(action, DiscoverNetworkServices):
            self.ip_status[action.ip_address] = DONE
        else:
            super()._process_last_action_failure()
        if self.ip_status.get(self.active_ip) == DONE:
            self.active_ip = None

    def _advance_killchain(self):
        if self._out_of_targets():
            self.ip_status = dict.fromkeys(self.ip_status, 0)
            self.unexplored_subnets = self.failed_subnets
            self.failed_subnets = set()
            self.active_ip = None
        return super()._advance_killchain()

    def _choose_ip(self):
        if self.active_ip is None:
            self.active_ip = random.choice([ip for ip, s in self.ip_status.items() if s < DONE])
        return super()._choose_ip()

    def _out_of_targets(self):
        # it stays on the critical server while it holds it
        return (not self.unexplored_subnets and min(self.ip_status.values()) >= DONE
                and self.ip_map.get(self.active_ip) != "Op_Server0")

    # The rest of the interface that CybORG expects from an agent.

    def set_initial_values(self, action_space, observation):
        pass

    def train(self, results):
        pass

    def end_episode(self):
        self.__init__()
