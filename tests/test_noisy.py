import random

import numpy as np
import pytest

from unseen_red.evaluate import BLUE
from unseen_red.gym_env import BlueEnv
from unseen_red.noisy import TARGETS, NoisyBLine, NoisyMeander
from CybORG.Agents import B_lineAgent, RedMeanderAgent
from CybORG.Shared.Actions import Impact
from CybORG.Shared.Actions.Action import InvalidAction


def play(red, blue, seed, steps=100):
    """Return [(red action, was it random)] of one episode."""
    env = BlueEnv(red, steps)
    observation, _ = env.reset(seed=seed)
    blue = BLUE[blue](seed)
    agent = env.cyborg.environment_controller.agent_interfaces["Red"].agent
    turns = []
    for _ in range(steps):
        observation, *_ = env.step(blue.get_action(observation))
        turns.append((env.cyborg.get_last_action("Red"), getattr(agent, "random_turn", False)))
    return turns


@pytest.mark.parametrize("red", ["noisy_b_line", "noisy_meander"])
@pytest.mark.parametrize("blue", BLUE)
def test_every_move_is_valid_and_about_30_percent_are_random(red, blue):
    turns = [turn for seed in range(30) for turn in play(red, blue, seed)]
    assert not any(isinstance(action, InvalidAction) for action, _ in turns)
    assert 0.27 < np.mean([is_random for _, is_random in turns]) < 0.33
    assert {type(action) for action, is_random in turns if is_random} == set(TARGETS)


def test_random_moves_do_not_change_the_plan():
    """Against a sleeping defender the plan is B_line's attack, only stretched in time."""
    attack = [type(action) for action, _ in play("b_line", "sleep", seed=0)]
    assert attack[14:] == [Impact] * 86
    for seed in range(20):
        plan = [type(action) for action, is_random in play("noisy_b_line", "sleep", seed)
                if not is_random]
        assert plan == attack[:len(plan)]


@pytest.mark.parametrize("noisy, original", [
    (NoisyBLine, B_lineAgent), (NoisyMeander, RedMeanderAgent)])
def test_plan_sees_only_the_results_of_its_own_moves(monkeypatch, noisy, original):
    seen = []
    monkeypatch.setattr(
        original, "get_action", lambda self, obs, space: seen.append((obs, set(space["hostname"]))))

    def result(turn):  # every turn finds a new host
        return {f"host{turn}": {"System info": {"Hostname": f"host{turn}"}}}

    space = {"subnet": {"s": True}, "ip_address": {"i": True}, "hostname": {"h": True}}
    random.seed(0)
    agent, expected, own_results = noisy(), [], []
    for turn in range(200):  # the observation of a turn is the result of the turn before
        if turn == 0 or not agent.random_turn:
            own_results.append(turn)
        agent.get_action(result(turn), space)
        if not agent.random_turn:
            expected.append((result(own_results[-1]), {f"host{t}" for t in own_results}))
    assert seen == expected
    assert 120 < len(seen) < 160


def test_random_targets_are_known_to_red():
    space = {"subnet": {"a": True, "b": False}, "ip_address": {"c": False, "d": True},
             "hostname": {"e": True, "f": False}}
    agent = NoisyBLine()
    targets = set()
    for _ in range(200):
        action = agent._random_action(space)
        targets.add(getattr(action, TARGETS[type(action)]))
    assert targets == {"a", "d", "e"}
