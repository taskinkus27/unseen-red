import pytest

from unseen_red.cyborg import make_cyborg
from CybORG.Agents import B_lineAgent, RedMeanderAgent
from CybORG.Shared.Actions import Remove, Restore, Sleep


def restore(host):
    return Restore(session=0, agent="Blue", hostname=host)


def play(red, seed, blue=None, steps=100):
    """Return [(red action, reward)]. `blue` maps a turn (from 0) to an action."""
    cyborg = make_cyborg(red, seed)
    turns = []
    for turn in range(steps):
        reward = cyborg.step(agent="Blue", action=(blue or {}).get(turn, Sleep())).reward
        turns.append((str(cyborg.get_last_action("Red")), reward))
    return turns


def impact_costs(turns):
    return [reward <= -10 for action, reward in turns if action.startswith("Impact")]


@pytest.mark.parametrize("red", [B_lineAgent, RedMeanderAgent])
def test_impact_costs_the_same_after_an_early_restore(red):
    turns = play(red, seed=1, blue={0: restore("Op_Server0")})
    costs = impact_costs(turns)
    assert len(costs) > 10 and all(costs)


def test_restore_ends_the_cost_until_the_next_impact():
    turns = play(B_lineAgent, seed=1, blue={30: restore("Op_Server0")})
    assert turns[29][1] <= -10
    after = turns[30:]
    first = next(i for i, (action, reward) in enumerate(after) if reward <= -10)
    assert first > 0  # the restore itself stops the damage
    assert after[first][0].startswith("Impact")
    assert all(reward <= -10 for _, reward in after[first:])


def test_restored_services_keep_their_process():
    cyborg = make_cyborg(B_lineAgent, seed=0)
    hosts = cyborg.environment_controller.state.hosts
    before = {name: host.services["OTService"]["process"]
              for name, host in hosts.items() if "OTService" in host.services}
    assert list(before) == ["Op_Server0"]
    cyborg.step(agent="Blue", action=restore("Op_Server0"))
    server = hosts["Op_Server0"]
    assert server.services["OTService"]["process"] == before["Op_Server0"]
    assert server.get_process(before["Op_Server0"]).name == "OTService"


def test_removing_one_host_forever_does_not_help():
    """The trick that the first PPO agent used in MiniCAGE."""
    remove = Remove(session=0, agent="Blue", hostname="User4")
    turns = play(B_lineAgent, seed=1, blue=dict.fromkeys(range(100), remove))
    assert sum(reward for _, reward in turns) < -1000


@pytest.mark.parametrize("red", [B_lineAgent, RedMeanderAgent])
def test_same_seed_gives_the_same_episode(red):
    assert play(red, seed=3) == play(red, seed=3)
    assert play(red, seed=3) != play(red, seed=4)
