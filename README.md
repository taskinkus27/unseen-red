# unseen-red

Does a reinforcement learning agent that defends a network cope better with an attacker it has
never seen if it was trained against several attackers instead of one?

This project studies that question with PPO defenders in the
[CAGE Challenge 2](https://github.com/cage-challenge/cage-challenge-2) environment.

> **Status:** early work, no results yet. Training and evaluation run in the debugged CybORG;
> `results/baselines.csv` holds the scripted baselines. MiniCAGE was tried first, but it differs from
> CybORG once a defender acts ([docs/simulator-checks.md](docs/simulator-checks.md)).

## Planned experiment

| Training setup | Attacker during training |
|----------------|--------------------------|
| 1 | B_line only |
| 2 | Meander only |
| 3 | B_line or Meander, chosen at random for each episode |

- Every trained agent is tested against B_line, Meander and a new attacker that is not used for
  training or tuning.
- All setups use the same number of training steps, the same hyperparameters and 5 seeds each.
- Baselines: a defender that does nothing, a random defender and a rule-based defender.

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

## Limitations

Everything here runs in a simulation with scripted attackers. The results will not show how such
an agent would perform in a real network.

## Acknowledgements

The project uses the debugged CybORG and, for comparison, MiniCAGE from
[CybORG++](https://github.com/alan-turing-institute/CybORG_plus_plus)
([Emerson et al., 2024](https://arxiv.org/abs/2410.16324)).

## License

The code in this repository is released under the [MIT License](LICENSE). Third-party software
keeps its own license.
