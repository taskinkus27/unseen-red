import numpy as np
import pytest

from unseen_red.evaluate import BLUE, RED, RandomBlue, evaluate, run_episode


@pytest.mark.parametrize("red", RED)
@pytest.mark.parametrize("blue", BLUE)
def test_episode_depends_only_on_its_seed(red, blue):
    first = run_episode(red, blue, steps=60, seed=1)
    np.random.seed(99)
    np.testing.assert_array_equal(run_episode(red, blue, steps=60, seed=1), first)
    # B_line against a sleeping defender plays almost the same episode every time
    others = [run_episode(red, blue, steps=60, seed=s) for s in range(2, 22)]
    assert any((other != first).any() for other in others)


def test_shorter_episode_is_the_start_of_the_longer_one():
    long = run_episode("meander", "react_restore", steps=100, seed=3)
    np.testing.assert_array_equal(
        run_episode("meander", "react_restore", steps=30, seed=3), long[:30])


def test_statistics():
    rows = evaluate("b_line", "random", episodes=5, lengths=[10, 40], seed=7)
    seeds = np.random.SeedSequence(7).generate_state(5)
    returns = [run_episode("b_line", "random", 40, int(s)).sum() for s in seeds]
    assert [row["steps"] for row in rows] == [10, 40]
    assert rows[1]["mean"] == pytest.approx(np.mean(returns), abs=0.01)
    assert rows[1]["sd"] == pytest.approx(np.std(returns, ddof=1), abs=0.01)
    assert rows[1]["se"] == pytest.approx(np.std(returns, ddof=1) / 5**0.5, abs=0.01)


def test_random_defender_uses_every_action():
    agent = RandomBlue(0)
    assert {agent.get_action(None).item() for _ in range(2000)} == set(range(53))
