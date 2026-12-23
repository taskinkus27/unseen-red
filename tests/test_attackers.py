import numpy as np
import pytest

from unseen_red.attackers import USER_HOSTS, RandomStartBLine
from mini_CAGE.minimal import HOSTS, SimplifiedCAGE
from mini_CAGE.test_agent import B_line_minimal

EPISODES = 20


def start_at(host):
    agent = RandomStartBLine(seed=0)
    agent.start_host = HOSTS.index(host)
    return agent


def play(agent, blue_action, steps=100):
    """Yield (env, red observation, red action) for every step of one episode."""
    env = SimplifiedCAGE(num_envs=1)
    state, _ = env.reset()
    for _ in range(steps):
        action = agent.get_action(state["Red"])
        yield env, state["Red"], action
        state, _, _, _ = env.step(
            red_action=action, blue_action=np.array([[blue_action()]]))


# Links from CybORG's Scenario2.yaml.
@pytest.mark.parametrize(
    "user, enterprise",
    [("user1", "ent1"), ("user2", "ent1"), ("user3", "ent0"), ("user4", "ent0")])
def test_attack_path_from_each_start_host(user, enterprise):
    np.random.seed(0)
    names = []
    for env, _, action in play(start_at(user), blue_action=lambda: 0):
        name = env.action_mapping["Red"][action.item()]
        if not names or names[-1] != name:  # a failed exploit is repeated
            names.append(name)

    def take(host):
        return [f"network_{host}", f"exploit_{host}", f"escalate_{host}"]

    assert names == (
        ["remote_sub2"] + take(user) + take(enterprise)
        + ["remote_sub0"] + take("ent2") + take("opserv") + ["impact_opserv"])


def test_same_as_minicage_b_line_when_started_at_user1():
    np.random.seed(1)
    rng = np.random.default_rng(1)
    original = B_line_minimal()
    for _ in range(EPISODES):
        for _, obs, action in play(start_at("user1"), lambda: rng.integers(53)):
            np.testing.assert_array_equal(action, original.get_action(obs))


def test_only_valid_actions_against_a_random_defender():
    np.random.seed(2)
    rng = np.random.default_rng(2)
    agent = RandomStartBLine(seed=2)
    for _ in range(EPISODES):
        agent.reset()
        for env, _, action in play(agent, lambda: rng.integers(53)):
            mask = env.get_mask(env.state, env.current_decoys)["Red"]
            assert mask[0, action.item()] == 1


def test_start_host_is_kept_during_an_episode():
    np.random.seed(3)
    rng = np.random.default_rng(3)
    agent = RandomStartBLine(seed=3)
    start = agent.start_host
    for _ in play(agent, lambda: rng.integers(53)):
        assert agent.start_host == start


def draw_starts(seed, n):
    agent = RandomStartBLine(seed=seed)
    starts = []
    for _ in range(n):
        agent.reset()
        starts.append(agent.start_host)
    return starts


def test_reset_draws_the_start_host_uniformly():
    hosts, counts = np.unique(draw_starts(seed=4, n=8000), return_counts=True)
    assert list(hosts) == USER_HOSTS
    assert np.all(np.abs(counts / 8000 - 0.25) < 0.03)


def test_start_hosts_depend_only_on_the_agent_seed():
    np.random.seed(0)
    first = draw_starts(seed=5, n=50)
    np.random.seed(1)
    assert draw_starts(seed=5, n=50) == first
    assert draw_starts(seed=6, n=50) != first


def test_batched_environments_are_refused():
    state, _ = SimplifiedCAGE(num_envs=2).reset()
    with pytest.raises(ValueError):
        RandomStartBLine(seed=0).get_action(state["Red"])
