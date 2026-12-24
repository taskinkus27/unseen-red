# Does training against several attackers help a PPO network defender against an unseen one?

*Outline for the technical report, 4 to 6 pages. The points say what each section will contain.*

## Abstract
- Question, setup (3 training setups, 5 seeds, 2 unseen attackers), main result, main limit.

## 1. Introduction
- Why a defender that only knows one attacker is a risk.
- Research question. Contribution: a controlled comparison, not a new method.

## 2. Background and related work
- CAGE Challenge 2 and CybORG++; the network, the actions and the rewards.
- Closest studies: Wolk et al. (2022) and King et al. (2025), and what they leave open.

## 3. Method
- 3.1 Environment and interface: 78 observations, 53 actions, difference from the official one.
- 3.2 Simulator checks: problems found in MiniCAGE and CybORG, and why CybORG is used.
- 3.3 Attackers: B_line, Meander and the two noisy ones.
- 3.4 Training: PPO, 1 million steps, same hyperparameters for all setups.
- 3.5 Evaluation: 1000 episodes, the model as the unit, analysis plan fixed before the results.

## 4. Results
- 4.1 Learning curves: all 15 trainings level off (figure).
- 4.2 Main comparison on seen and unseen attackers (table and figure).
- 4.3 Check that no model exploits the simulator.

## 5. Why the B_line specialist fails against Meander
- 5.1 Where the penalty comes from: user hosts, enterprise servers, critical server.
- 5.2 The shortcut: leaving user hosts to the attacker is right against B_line, wrong against Meander.
- 5.3 Interventions: change one behaviour at a time (table), including the one with a mixed outcome.
- 5.4 How the mixed agent changes its behaviour with the attacker, and where it still fails.

## 6. Discussion and limitations
- When mixed training is worth its cost.
- Related unseen attackers, half the episodes per attacker, few seeds, simulation only.

## 7. Conclusion and future work
- Answer to the question. Next: an attacker with a new strategy, a larger budget for mixed training.

## References
