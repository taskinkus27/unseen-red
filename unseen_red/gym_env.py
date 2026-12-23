"""Gymnasium view of the defender: the attacker is part of the environment."""

import gymnasium as gym
import numpy as np

from .env import NUM_HOSTS, make_sim
from .evaluate import RED

NUM_ACTIONS = 1 + 4 * NUM_HOSTS  # sleep, then analyse/decoy/remove/restore per host
MAX_OBSERVATION = 4  # most decoys on one host; all other values are 0, 1 or 2


class BlueEnv(gym.Env):
    """Defend against one scripted attacker for a fixed number of steps.

    The end of an episode is a time limit, not a result of play, so it is reported as
    `truncated`. PPO then still counts the value of the state that comes after it.

    MiniCAGE draws from NumPy's global generator, which `reset(seed=...)` seeds as well. Use
    one process per environment (SubprocVecEnv), so that environments do not share it.
    """

    def __init__(self, red, steps):
        self.red_name = red
        self.steps = steps
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)
        self.observation_space = gym.spaces.Box(
            0, MAX_OBSERVATION, shape=(6 * NUM_HOSTS,), dtype=np.float32)
        self.sim = make_sim()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
        self.red = RED[self.red_name](int(self.np_random.integers(2**32)))
        self.state, _ = self.sim.reset()
        self.t = 0
        return self._observation(), {}

    def step(self, action):
        red_action = np.asarray(self.red.get_action(self.state["Red"])).astype(int)
        self.state, reward, _, _ = self.sim.step(
            red_action=red_action, blue_action=np.array([[int(action)]]))
        self.t += 1
        truncated = self.t >= self.steps
        return self._observation(), reward["Blue"].item(), False, truncated, {}

    def _observation(self):
        return self.state["Blue"][0].astype(np.float32)
