# Analysis plan for the second study

Draft of 2026-12-25, written before any model of this study was trained. Later changes are listed at the end with
their date and reason.

## 1. What is already known

The first study ([report.md](report.md)) used 5 seeds per setup, and its results are known, also those against the
unseen attackers. They led to the expectations and choices below. They are therefore **not** pooled with the new
seeds in the main analysis; they are reported next to them.

Single and mixed training have been compared before (Nyberg and Johnson 2023; McFadden et al. 2026). There, the
mixture had trained on every attacker it was tested against. This study adds attackers that are new to all setups, a
control for the training budget, and tests of why an agent fails.

## 2. Training

- **Setups:** B_line only, Meander only, mixed (one of the two per episode, equal probability).
- **Seeds:** 20 new ones per setup, 600 to 2500 in steps of 100. None was used before.
- **Budget:** every training runs for 2 million steps, and the model is also saved after 1 million. This gives both
  budgets, B = 1M and 2B = 2M, from one run. Before the study starts, a test must show that the model saved at 1M is the
  same as one from a training of 1M steps with the same seed.
- PPO, hyperparameters, interface and simulator stay as in the first study. Blue acts before red in every step.
- A run that crashes is repeated with the same seed. No model is left out because of its score.

## 3. Attackers for the test

They are reported in groups, because they are not equally new:

1. **Training attackers:** B_line, Meander.
2. **Perturbed training attackers:** noisy B_line, noisy Meander. Not used in training, but about 70% of their turns follow a plan
   that two of the three setups know.
3. **A different plan:** HeuristicRed, unchanged since the first study.
4. **Learned attackers:** see Section 7.

Each model plays 1000 episodes of 100 steps per attacker, always taking its most likely action, with the same
episode seeds for all models. Sleep, random and rule-based defenders are the baselines.

## 4. Main question

The unit is the trained model: its mean reward over the 1000 episodes.

**Primary outcome:** reward against HeuristicRed at budget B. Two comparisons:

- mixed minus B_line only
- mixed minus Meander only

For each: the difference of the means with a 95% Welch t interval, and p values with Holm's correction for the two
comparisons. A percentile bootstrap is not used, because it is unreliable for this number of seeds (Colas et al. 2019). A
bootstrap-t interval is given as a check.

How the result will be worded:

- interval without 0: one setup is better;
- interval completely between -5 and +5: practically equal (5 points are the cost of five restores);
- otherwise: not decided by this study.

Expected from the first study: about +31 against B_line only and about -2 against Meander only. With 20 seeds and the
same spread, the intervals would be about ±13 and ±2 points wide.

## 5. Variety or budget?

At equal total budget, the mixed agent meets each attacker only half as often. At B and 2B, for groups 2 and 3:

- mixed at 2B against the specialists at B: same number of episodes per attacker;
- mixed at 2B against the specialists at 2B: same number of updates;
- 2B against B within each setup (paired, same run): the effect of longer training alone.

A gain is credited to variety only if it also holds at equal total budget. These comparisons are secondary: intervals
without p values.

## 6. Why do agents fail?

The four changes of the first study are repeated on the 20 new B_line specialists at budget B, against Meander and, as a new test,
against HeuristicRed. Each change is also tested against B_line, so that a repair that only moves the
weakness is visible. Main comparison: restoring user hosts against no change, paired by model. The behaviour measures and the
recomputation of the reward stay as they were.

## 7. Learned attackers

Two kinds, reported separately:

- **Neutral:** trained against the rule-based defender only, and the same for all setups. A test on a new attacker.
- **Dedicated:** trained against one frozen defender, with the same budget for every defender and several attacker seeds. The
  result is a lower bound of the weakness of that defender, not its worst case.

Architecture, budget, number of attackers and the criterion for a strong enough attacker will be added here after a trial
against the rule-based defender, and before any defender of this study meets a learned attacker.

## 8. Also reported

All seeds in one figure, median, the worst quarter of the models, the rate of episodes in which red reached the critical
server, scores after 30 and 50 steps, and every result that contradicts the first study. Anything not listed in
this plan is marked as exploratory.

## Changes

None.
