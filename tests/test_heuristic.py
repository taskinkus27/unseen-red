import os
import subprocess
import sys

import pytest

from unseen_red.evaluate import BLUE
from unseen_red.gym_env import RED, BlueEnv
from CybORG.Agents import HeuristicRed
from CybORG.Shared.Actions import (
    DiscoverNetworkServices, DiscoverRemoteSystems, ExploitRemoteService, Impact,
    PrivilegeEscalate)
from CybORG.Shared.Actions.Action import InvalidAction


def describe(action):  # CybORG cannot print an exploit that did not start
    target = [getattr(action, name, "") for name in ("subnet", "ip_address", "hostname")]
    return f"{type(action).__name__} {''.join(map(str, target))}"


def play(red, blue, seed, steps=100):
    """Return the red actions and the blue rewards of one episode."""
    env = BlueEnv(red, steps)
    observation, _ = env.reset(seed=seed)
    blue = BLUE[blue](seed)
    actions, rewards = [], []
    for _ in range(steps):
        observation, reward, *_ = env.step(blue.get_action(observation))
        actions.append(env.cyborg.get_last_action("Red"))
        rewards.append(reward)
    return actions, rewards


@pytest.mark.parametrize("blue", BLUE)
def test_every_move_is_valid_and_no_episode_stops(blue):
    for seed in range(60):
        actions, _ = play("heuristic", blue, seed)
        assert len(actions) == 100
        assert not any(isinstance(action, InvalidAction) for action in actions)


@pytest.mark.parametrize("blue", ["sleep", "react_restore"])
def test_plays_like_the_original_when_the_original_does_not_stop(monkeypatch, blue):
    class Original(HeuristicRed):
        def get_action(self, observation, action_space):
            return super().get_action(observation)

        def set_initial_values(self, action_space, observation):
            pass

        def train(self, results):
            pass

        def end_episode(self):
            self.__init__()

    monkeypatch.setitem(RED, "original", Original)
    for seed in range(20):
        ours, theirs = play("heuristic", blue, seed), play("original", blue, seed)
        assert list(map(describe, ours[0])) == list(map(describe, theirs[0]))
        assert ours[1] == theirs[1]


def test_finishes_one_host_before_the_next():
    """Against a sleeping defender every scan of a host is followed by its exploit."""
    for seed in range(20):
        actions, _ = play("heuristic", "sleep", seed)
        for now, after in zip(actions, actions[1:]):
            if isinstance(now, DiscoverNetworkServices):
                assert isinstance(after, ExploitRemoteService)
                assert after.ip_address == now.ip_address
        assert isinstance(actions[-1], Impact)


def agent_after(action, statuses):
    agent = RED["heuristic"]()
    agent.ip_status = dict(statuses)
    agent.ip_map = dict.fromkeys(statuses)
    agent.active_ip = next(iter(statuses))
    agent.last_action = action
    return agent


def test_a_failed_scan_gives_the_host_up():
    scan = DiscoverNetworkServices(session=0, agent="Red", ip_address="a")
    action = agent_after(scan, {"a": 0, "b": 0}).get_action({"success": False}, {})
    assert isinstance(action, DiscoverNetworkServices) and action.ip_address == "b"


def test_starts_over_when_no_target_is_left():
    scan = DiscoverRemoteSystems(session=0, agent="Red", subnet="s")
    agent = agent_after(scan, {"a": 3, "b": 3})
    agent.unexplored_subnets = {"s"}
    assert agent.get_action({"success": False}, {}).subnet == "s"
    assert agent.ip_status == {"a": 0, "b": 0}


def test_stays_on_a_critical_server_that_it_holds():
    escalate = PrivilegeEscalate(session=0, agent="Red", hostname="Op_Server0")
    agent = agent_after(escalate, {"a": 2})
    agent.ip_map = {"a": "Op_Server0"}
    for _ in range(3):
        assert isinstance(agent.get_action({"success": True}, {}), Impact)


def test_leaves_the_critical_server_after_a_failed_exploit():
    exploit = ExploitRemoteService(session=0, agent="Red", ip_address="a")
    agent = agent_after(exploit, {"a": 1, "b": 0})
    agent.ip_map = {"a": "Op_Server0", "b": None}
    action = agent.get_action({"success": False}, {})
    assert isinstance(action, DiscoverNetworkServices) and action.ip_address == "b"


def test_never_repeats_failing_moves_for_long():
    env = BlueEnv("heuristic", 100)
    for seed in range(60):  # the original is stuck in about one of nine of these episodes
        observation, _ = env.reset(seed=seed)
        blue, failures = BLUE["random"](seed), 0
        for _ in range(100):
            observation, *_ = env.step(blue.get_action(observation))
            success = env.cyborg.get_observation("Red")["success"] == True  # noqa: E712 (an enum)
            failures = 0 if success else failures + 1
            assert failures < 10


def test_episode_does_not_depend_on_the_process():
    """Hashes of addresses differ between processes; the attack must not depend on them."""
    code = ("from tests.test_heuristic import describe, play; "
            "print([describe(a) for s in range(5) for a in play('heuristic', 'random', s)[0]])")
    outputs = {subprocess.run([sys.executable, "-c", code],
                              env={**os.environ, "PYTHONHASHSEED": seed},  # Windows needs the rest
                              capture_output=True, text=True, check=True).stdout
               for seed in ("1", "2")}
    assert len(outputs) == 1 and len(outputs.pop()) > 1000
