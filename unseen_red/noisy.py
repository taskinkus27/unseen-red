"""The attackers that no defender sees during training or tuning."""

import random

from CybORG.Agents import B_lineAgent, RedMeanderAgent
from CybORG.Shared.Actions import (
    DiscoverNetworkServices, DiscoverRemoteSystems, ExploitRemoteService, Impact,
    PrivilegeEscalate)
from CybORG.Shared.ActionSpace import ActionSpace

# The action types of B_line and Meander, each with the kind of target it needs.
TARGETS = {
    DiscoverRemoteSystems: "subnet",
    DiscoverNetworkServices: "ip_address",
    ExploitRemoteService: "ip_address",
    PrivilegeEscalate: "hostname",
    Impact: "hostname",
}


class Noisy:
    """Makes a red agent choose a random valid move in 30% of its turns.

    A random move is one of the five action types with a target that red knows. Valid means
    what CybORG checks; the move can still fail, for example an exploit before a scan.

    The agents choose their next step from the result of their last one. They therefore never
    see the result of a random move, nor targets that only a random move has found: the plan
    waits for a turn and then goes on. The move itself is real, so it can win or scan hosts that
    the plan would reach later or never.
    """

    noise = 0.3

    def __init__(self):
        super().__init__()
        self._forget()

    def _forget(self):
        self.random_turn = False
        self.plan_space = ActionSpace([], "Red", [])  # the targets that the plan knows

    def get_action(self, observation, action_space):
        if not self.random_turn:
            self.plan_observation = observation
            self.plan_space.update(observation)
        self.random_turn = random.random() < self.noise
        if self.random_turn:
            return self._random_action(action_space)
        return super().get_action(self.plan_observation, self.plan_space.get_action_space())

    def _random_action(self, action_space):
        action = random.choice(list(TARGETS))
        kind = TARGETS[action]
        target = random.choice([t for t, known in action_space[kind].items() if known])
        return action(session=0, agent="Red", **{kind: target})

    def end_episode(self):
        super().end_episode()
        self._forget()


class NoisyBLine(Noisy, B_lineAgent):
    pass


class NoisyMeander(Noisy, RedMeanderAgent):
    def _process_failed_ip(self):
        """Meander's rule: after a failed exploit, attack the hosts of the last subnet again.

        The original assumes that it exploited every host it escalated on. Here a random move
        may have done that, and then the plan has no address to forget.
        """
        self.exploited_ips.remove(self.last_ip)
        for subnet in ("Op", "Ent"):
            hosts = [host for host in self.escalated_hosts if subnet in host]
            for host in hosts:
                self.escalated_hosts.remove(host)
                if self.host_ip_map.get(host) in self.exploited_ips:
                    self.exploited_ips.remove(self.host_ip_map[host])
            if hosts:
                break
