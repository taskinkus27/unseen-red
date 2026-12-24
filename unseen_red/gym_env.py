"""Gymnasium view of the defender in CybORG: the attacker is part of the environment."""

import random

import gymnasium as gym
import numpy as np
from CybORG.Agents import B_lineAgent, RedMeanderAgent
from CybORG.Agents.Wrappers import BlueTableWrapper
from CybORG.Shared.Actions import (
    Analyse, DecoyApache, DecoyFemitter, DecoyHarakaSMPT, DecoySmss, DecoySSHD, DecoySvchost,
    DecoyTomcat, DecoyVsftpd, Remove, Restore, Sleep)

from .cyborg import make_cyborg
from .heuristic import Heuristic
from .noisy import NoisyBLine, NoisyMeander

RED = {"b_line": B_lineAgent, "meander": RedMeanderAgent,
       "noisy_b_line": NoisyBLine, "noisy_meander": NoisyMeander, "heuristic": Heuristic}
# for the final test, never for training or tuning
UNSEEN = {"noisy_b_line", "noisy_meander", "heuristic"}

# Every host with its decoys, in the order in which they are placed. Hosts and order are those
# of MiniCAGE (`HOSTS`, `HOST_DECOYS`), which follows the CAGE 2 entry of Cardiff University.
DECOYS = {
    "Defender": (DecoyHarakaSMPT, DecoyTomcat, DecoyApache, DecoyVsftpd),
    "Enterprise0": (DecoyHarakaSMPT, DecoyTomcat, DecoyVsftpd, DecoyApache),
    "Enterprise1": (DecoyFemitter,),
    "Enterprise2": (DecoyFemitter,),
    "Op_Host0": (),
    "Op_Host1": (),
    "Op_Host2": (),
    "Op_Server0": (DecoyHarakaSMPT, DecoyApache, DecoyTomcat, DecoyVsftpd),
    "User0": (),
    "User1": (DecoyApache, DecoyTomcat, DecoySmss, DecoySvchost),
    "User2": (DecoyFemitter, DecoyTomcat, DecoyApache, DecoySSHD),
    "User3": (DecoyVsftpd, DecoySSHD),
    "User4": (DecoyVsftpd,),
}
HOSTS = tuple(DECOYS)
NUM_HOSTS = len(HOSTS)
NUM_ACTIONS = 1 + 4 * NUM_HOSTS  # sleep, then analyse/decoy/remove/restore per host
MAX_OBSERVATION = 4  # most decoys on one host; all other values are 0, 1 or 2


class BlueEnv(gym.Env):
    """Defend against a scripted attacker for a fixed number of steps.

    `red` is the name of the attacker, or a list of names from which `reset` draws one with
    equal probability. The defender is not told which one it is; `info["red"]` is for logs.

    The observation has 78 numbers:
    - 52 from CybORG's BlueTableWrapper, four bits per host: activity of this turn
      (none 00, scan 10, exploit 11) and access (no 00, unknown 10, user 01, privileged 11);
    - 13 scan memories: 2 for activity in this turn, 1 for activity in an earlier turn;
    - 13 counts of the decoys that can still be placed.
    The last 26 only repeat what the defender has seen or done, for an agent without memory.

    The end of an episode is a time limit, not a result of play, so it is reported as
    `truncated`. PPO then still counts the value of the state that comes after it.

    CybORG draws from the global generators of `random` and NumPy, which `reset(seed=...)`
    seeds as well. Use one process per environment (SubprocVecEnv), so that environments do
    not share them.

    `opserv_step` is the step after which the attacker first had a session on the critical
    server Op_Server0, infinity if it has not. It is for statistics, the defender never sees it.
    """

    def __init__(self, red, steps):
        self.steps = steps
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)
        self.observation_space = gym.spaces.Box(
            0, MAX_OBSERVATION, shape=(6 * NUM_HOSTS,), dtype=np.float32)
        self.names = [red] if isinstance(red, str) else list(red)
        self.simulators = {name: make_cyborg(RED[name]) for name in self.names}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        # np_random is not the global generator, so the draw does not change the episode itself
        self.red = self.names[self.np_random.integers(len(self.names))]
        self.cyborg = self.simulators[self.red]
        self.table = BlueTableWrapper(self.cyborg, output_mode="vector")
        self.t = 0
        self.opserv_step = np.inf
        self.scans = np.zeros(NUM_HOSTS)
        self.decoys = {host: list(decoys) for host, decoys in DECOYS.items()}
        return self._observation(self.table.reset("Blue").observation), {"red": self.red}

    def step(self, action):
        result = self.table.step("Blue", self._cyborg_action(int(action)))
        self._update_decoys(result.action)
        self.t += 1
        sessions = self.cyborg.environment_controller.state.sessions["Red"].values()
        if any(session.host == "Op_Server0" for session in sessions):
            self.opserv_step = min(self.opserv_step, self.t)
        truncated = self.t >= self.steps
        return (self._observation(result.observation), float(result.reward), False, truncated,
                {"red": self.red})

    def _cyborg_action(self, action):
        if action == 0:
            return Sleep()
        kind, host = divmod(action - 1, NUM_HOSTS)
        host = HOSTS[host]
        if kind == 1 and not self.decoys[host]:
            return Sleep()  # nothing left to place
        decoy = self.decoys[host][0] if self.decoys[host] else None
        action_class = (Analyse, decoy, Remove, Restore)[kind]
        return action_class(session=0, agent="Blue", hostname=host)

    def _update_decoys(self, action):
        if isinstance(action, Restore):  # restore also deletes the decoys of the host
            self.decoys[action.hostname] = list(DECOYS[action.hostname])
        elif type(action) in DECOYS.get(getattr(action, "hostname", None), ()):
            if self.cyborg.get_observation("Blue")["success"] == True:  # noqa: E712 (an enum)
                self.decoys[action.hostname].remove(type(action))

    def _observation(self, table):
        active = table.reshape(NUM_HOSTS, 4)[:, 0] == 1
        self.scans = np.where(active, 2, np.minimum(self.scans, 1))
        left = [len(self.decoys[host]) for host in HOSTS]
        return np.concatenate([table, self.scans, left]).astype(np.float32)
