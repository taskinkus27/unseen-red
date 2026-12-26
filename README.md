# unseen-red

Does a reinforcement learning agent that defends a network cope better with an attacker it has
never seen if it was trained against several attackers instead of one?

This project studies that question with PPO defenders in the
[CAGE Challenge 2](https://github.com/cage-challenge/cage-challenge-2) environment.

**Short answer:** in this experiment, mixed training was never the best choice against an unseen
attacker, but it was a safe one, also against an attacker with a new strategy. A specialist did
slightly better when the unseen attacker resembled the one it was trained on. Training on B_line alone was
brittle and could do worse than a simple rule. Training on Meander alone was nearly as robust as the
mixture, so which attacker is used may matter as much as how many.

## Results

Mean reward over 100 steps, closer to 0 is better. Mean ± standard deviation over 5 training seeds,
each measured on 1000 episodes. The rule-based defender restores every host on which it sees an
intruder.

| Attacker | B_line only | Meander only | Mixed | Rule-based |
|---|---|---|---|---|
| B_line | -22.4 ± 3.4 | -63.8 ± 14.9 | -26.2 ± 3.5 | -104.4 |
| Meander | -211.2 ± 136.2 | -26.5 ± 1.3 | -32.4 ± 4.6 | -67.8 |
| Noisy B_line (unseen) | -24.3 ± 1.3 | -39.1 ± 6.8 | -27.1 ± 0.8 | -66.7 |
| Noisy Meander (unseen) | -111.4 ± 57.0 | -28.0 ± 2.5 | -32.2 ± 1.6 | -48.1 |
| HeuristicRed (unseen) | -82.7 ± 27.4 | -50.0 ± 4.0 | -51.7 ± 3.0 | -76.1 |

![Penalty of every trained model against the five attackers](docs/results.png)

- **Mixed training is robust, not optimal.** On both noisy attackers it is 3 to 4 points behind the
  specialist that trained on the related attacker. It is 12 points ahead of the other specialist on
  noisy B_line and 79 points ahead on noisy Meander.
- **This also holds for a new strategy.** Against HeuristicRed the mixed models are 31 points ahead of the
  models trained on B_line and about equal to those trained on Meander. The plan is new, but most of
  the situations are not: 90% of what the Meander models see against it also occurs against Meander.
- **Training on B_line alone is brittle.** Against both Meander variants these models score below
  the rule-based defender, and so do three of the five against HeuristicRed. Noisy Meander reaches the critical server in 24% of their episodes, and in
  1% of the episodes of the mixed models.
- **Training on Meander alone transfers better.** These models beat the rule-based defender against
  all five attackers.

**Why the B_line specialist fails.** Against B_line it learns to leave compromised user hosts alone,
which is cheaper there: B_line uses only one of them. Meander takes all of them and from
there reaches the critical server, which these agents often do not restore. Adding one rule, restore a
user host when an intruder is seen on it, improves the score against Meander from -222 to -58, but
makes it worse against B_line, from -22 to -53. The details are in the
[technical report](docs/report.md).

The full numbers, also for 30 and 50 steps, are in [results/main.csv](results/main.csv),
[results/baselines.csv](results/baselines.csv) and [results/heuristic.csv](results/heuristic.csv).

## Experiment

| Training setup | Attacker during training |
|----------------|--------------------------|
| 1 | B_line only |
| 2 | Meander only |
| 3 | B_line or Meander, chosen at random for each episode |

- Every trained agent is tested against B_line, Meander and three attackers that were not used for
  training or tuning. Noisy B_line and noisy Meander make a random valid move in 30% of their turns.
  HeuristicRed has a plan of its own: it takes over one random host completely before it chooses the next. It
  comes with CybORG and got three extra rules so that it lasts an episode
  ([unseen_red/heuristic.py](unseen_red/heuristic.py)). It was added after the results against the other
  attackers were known, but it was fixed before any trained agent met it.
- All setups use PPO with the same hyperparameters, 1 million training steps and 5 seeds each.
- Baselines: a defender that does nothing, a random defender and a rule-based defender.
- Training and evaluation run in the debugged CybORG. MiniCAGE was tried first, but it differs from
  CybORG once a defender acts ([docs/simulator-checks.md](docs/simulator-checks.md)).

This is meant as a careful controlled comparison, not a new method. Related work is in
[docs/literature.md](docs/literature.md).

## Interface of the defender

The agent sees 78 numbers and chooses one of 53 actions, as in MiniCAGE. This is not the official
CAGE 2 interface (52 numbers, 145 actions), so scores are not directly comparable with work that
uses it:

- The observation adds a scan memory and the number of decoys left for every host. Both only repeat
  what the defender has already seen or done.
- One decoy action per host places the next decoy from a fixed list, so the agent does not choose the
  type of decoy.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). The simulator is cloned separately at a fixed commit.

```
git clone https://github.com/alan-turing-institute/CybORG_plus_plus external/CybORG_plus_plus
git -C external/CybORG_plus_plus checkout 864f72b
uv sync
uv run pytest
uv run python -m unseen_red.train configs/ppo.toml --setup mixed --seed 100 --output runs/main/mixed_s100
uv run python -m unseen_red.evaluate configs/baselines.toml results/baselines.csv
uv run python -m unseen_red.evaluate configs/main.toml results/main.csv
uv run python -m unseen_red.evaluate configs/heuristic.toml results/heuristic.csv
uv run python -m unseen_red.behaviour configs/behaviour.toml results/behaviour.csv
uv run python -m unseen_red.curves runs/main results/curves.csv
uv run python -m unseen_red.plot
```

`configs/main.toml`, `configs/heuristic.toml` and `configs/behaviour.toml` expect all 15 models: the setups `b_line`, `meander` and `mixed` with the seeds
100, 200, 300, 400 and 500. On a MacBook Air M5 one training took 6 to 9 minutes, the evaluation of
all models about 30 minutes and the behaviour analysis about 12 minutes. The trained models are not in the repository.

## Second study (in progress)

A larger study with 20 new seeds per setup and two training budgets is planned in
[docs/analysis-plan.md](docs/analysis-plan.md). It has no results yet. Its 60 trainings are started with one command, which can be stopped
and goes on where it was:

```
uv run python -m unseen_red.train_all configs/study2.toml runs/study2
```

## Limitations

- Everything runs in a simulation with scripted attackers. The results do not show how such an agent
  would perform in a real network.
- Two of the unseen attackers are easier variants of the training attackers. Only one, HeuristicRed, has a
  new strategy. It leads to situations that resemble those against Meander, and for the rule-based
  defender it is easier than B_line. Stronger attackers were not tested.
- With the same total budget, a mixed agent sees each attacker in only about half of its episodes.
  Whether more training would close its gap to the specialists was not measured.
- Five seeds per setup are few, and the B_line-only results vary a lot between seeds.

## Acknowledgements

The project uses the debugged CybORG and, for comparison, MiniCAGE from
[CybORG++](https://github.com/alan-turing-institute/CybORG_plus_plus)
([Emerson et al., 2024](https://arxiv.org/abs/2410.16324)).

## License

The code in this repository is released under the [MIT License](LICENSE). Third-party software
keeps its own license.
