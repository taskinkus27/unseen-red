import numpy as np
import pytest

from unseen_red import env
from unseen_red.attackers import RandomStartBLine
from unseen_red.play import parse_action
from mini_CAGE.minimal import HOSTS
from mini_CAGE.test_agent import Meander_minimal


@pytest.mark.parametrize("red", [RandomStartBLine(seed=0), Meander_minimal()])
@pytest.mark.parametrize("blue_acts", [0.0, 0.3, 1.0])
def test_cost_sources_add_up_to_the_reward(red, blue_acts):
    np.random.seed(0)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(10):
        sim = env.make_sim()
        state, _ = sim.reset()
        for _ in range(100):
            blue = int(rng.integers(53)) if rng.random() < blue_acts else 0
            state, reward, _, _ = sim.step(
                red_action=red.get_action(state["Red"]).astype(int),
                blue_action=np.array([[blue]]))
            costs = env.cost_by_source(sim, blue)
            assert sum(costs.values()) == pytest.approx(reward["Blue"].item())
            seen |= set(costs)
    if blue_acts == 0.0:
        assert "impact on opserv" in seen
    else:
        assert "restore" in seen


def test_observation_covers_every_host_and_starts_clean():
    np.random.seed(0)
    state, _ = env.make_sim().reset()
    seen = env.describe_observation(state["Blue"])
    assert list(seen) == HOSTS
    assert all(access == "-" for _, access, _, _ in seen.values())


def test_analyse_reveals_admin_access():
    np.random.seed(0)
    sim = env.make_sim()
    state, _ = sim.reset()
    red = RandomStartBLine(seed=0)
    host = HOSTS[red.start_host]
    names = sim.action_mapping["Blue"]
    while env.red_access(sim).get(host) != "admin":
        state, _, _, _ = sim.step(
            red_action=red.get_action(state["Red"]), blue_action=np.array([[0]]))
    assert env.describe_observation(state["Blue"])[host][1] != "admin"
    state, _, _, _ = sim.step(
        red_action=np.array([[0]]),
        blue_action=np.array([[names.index(f"analyse_{host}")]]))
    assert env.describe_observation(state["Blue"])[host][1] == "admin"


def test_parse_action():
    names = env.make_sim().action_mapping["Blue"]
    assert parse_action("sleep", names) == 0
    assert names[parse_action("  Restore  ENT1 ", names)] == "restore_ent1"
    assert parse_action("restore", names) is None
    assert parse_action("", names) is None
