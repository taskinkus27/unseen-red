# Does training against several attackers help a PPO network defender against an unseen one?

Taşkın Kuş, Manisa Celal Bayar University

## Abstract

Reinforcement learning agents that defend a computer network are usually trained and tested against
the same scripted attackers. I compare three ways to train a PPO defender in CAGE Challenge 2: against
the attacker B_line only, against Meander only, and against a mixture of both, with the same budget,
the same hyperparameters and five training seeds each. The agents are then tested against three
attackers that were not used for training or tuning: noisy versions of B_line and Meander, and
HeuristicRed, a scripted attacker with a different plan. Mixed training was not the best choice against
any of them. The specialist for the related attacker scored 3 to 4 points better on the noisy attackers,
and the Meander specialist was about equal on HeuristicRed (-50 against -52). But mixed training avoided
the failure of the B_line specialist, which lost 111 points against noisy Meander where the mixed agent
lost 32 and a simple rule lost 48. This failure comes from a shortcut that pays off against B_line and
fails against Meander. Training on Meander alone was nearly as robust as the mixture, so which attacker
is used may matter as much as how many.

## 1. Introduction

An agent trained by reinforcement learning optimises its reward against the attackers in its simulator,
and nothing in that objective asks for sensible behaviour against others. An obvious remedy is to train
against more than one attacker. This report asks how much that helps:

> Does a defender trained against several attackers cope better with an attacker it has never seen
> than a defender trained against a single one?

The contribution is a controlled comparison, not a new method. The setups differ only in the attackers,
every setup is trained with several seeds, and the unseen attackers are kept out of training and tuning.
A second part tests the explanation for the main failure by changing one behaviour at a time.

## 2. Background and related work

**CAGE Challenge 2** [1] is a defence scenario in the CybORG simulator [2]. The network has 13 hosts:
user hosts, enterprise servers with the defender's own host, and an operational subnet with one critical
server. The attacker, red, starts with a permanent foothold on one user host. The defender, blue, acts
once per step: it can analyse a host, place a decoy service, remove an attacker with user-level access,
or restore a host to a clean state. Blue is only ever penalised: 0.1 per step for a compromised user or
operational host, 1 per step for a compromised enterprise or critical server, 10 per step while the
service on the critical server is stopped (Impact), and 1 for each restore.

**Single against mixed training.** Nyberg and Johnson [11] train PPO defenders on one of four scripted
attackers or on a mixture, with three seeds, in an attack-graph simulator. Some of their specialists did well against the
other attackers and one did not. In CAGE 2, the closest work is a case study by McFadden et al. [3]. They train
PPO agents on B_line, Meander or both, and test each on the two attackers. The mixed agent
again lies between the specialists: against Meander, for example, B_line-only scores -104, mixed -79 and
Meander-only -61. They use MiniCAGE. In both studies the mixture had trained on every
attacker of the test. Foley et al. [4] and Farooq [5] also report that specialists do poorly against the
other attacker.

**Unseen attackers.** Wolk et al. [6] test agents trained on both attackers against RandomMeander, which
may attack hosts again. Scripted baselines did better against it than against Meander, but nearly all
learned agents did worse. King et al. [7] use "sleepy" attackers that skip half of their turns, and
compare single and mixed training only in a figure. I found no study that tests both kinds of training,
with several seeds, on attackers that are new to all of them. More papers are discussed in
[literature.md](literature.md).

## 3. Method

**Simulator.** Training and evaluation use the debugged CybORG from CybORG++ [8]. Its fast
reimplementation MiniCAGE was rejected. In the version used, the first PPO agent scored almost 0 by
exploiting a bug, and after a correction the two simulators still disagreed once a defender acted. The
debugged CybORG had a problem of its own, which is corrected here: once the critical server had been
restored, later Impact actions were not penalised. See [simulator-checks.md](simulator-checks.md).

**Interface.** The agent sees 78 numbers: the 52 of the official CAGE 2 table, a scan memory per host and
the number of decoys left per host. It chooses one of 53 actions; the type of decoy follows a fixed order.
The official interface has 52 observations and 145 actions, so scores are not directly comparable with
work that uses it.

**Attackers.** B_line goes straight for the critical server through one user host and two enterprise
servers. Meander takes over the hosts of one subnet after another. The three others are used only for testing:

- **Noisy B_line** and **noisy Meander** make a random valid move in 30% of their turns; the plan then
  continues where it stopped.
- **HeuristicRed** has its own plan: it takes over one random known host completely before it picks the
  next. It comes with CybORG. The original stopped with an error in 59 of 150 episodes against a random
  defender, and it could repeat failing moves without end. Three rules correct this: it gives up a target after a
  failed scan, starts over when no target is left, and gives up the critical server after a failed
  exploit. They were fixed before any trained agent met it.

**Baselines.** The rule-based defender restores every host on which it sees an intruder. For this rule both noisy
attackers are easier than the originals, and HeuristicRed lies between Meander and B_line (Table 1), so raw
scores must not be compared across attackers. Doing nothing and acting at random score between -486 and
-1144 in every case.

**Training.** PPO [9] from Stable-Baselines3 [10] with default hyperparameters and network (two layers of
64 units), 8 parallel environments, scaled rewards, episodes of 100 steps and 1 million steps per
training. In the mixed setup one of the two attackers is drawn with equal probability for every episode, and
the agent is not told which. It therefore meets each attacker in about half as many episodes as a specialist does. The
training length was chosen with one exploratory seed that is not part of the results.

**Evaluation.** Each of the 15 models plays 1000 episodes of 100 steps against each attacker, always
taking its most likely action. The unit of analysis is the trained model: tables give the mean and
standard deviation of the five seed means. This plan was written down before the results were seen, but
not registered publicly. HeuristicRed was added after the results against the other four attackers were
known, with the same models and the same plan.

## 4. Results

All 15 trainings improve quickly and change little in the second half ([learning curves](curves.png)). No
seed collapsed.

| Attacker | B_line only | Meander only | Mixed | Rule-based |
|---|---|---|---|---|
| B_line | -22.4 ± 3.4 | -63.8 ± 14.9 | -26.2 ± 3.5 | -104.4 |
| Meander | -211.2 ± 136.2 | -26.5 ± 1.3 | -32.4 ± 4.6 | -67.8 |
| Noisy B_line (unseen) | -24.3 ± 1.3 | -39.1 ± 6.8 | -27.1 ± 0.8 | -66.7 |
| Noisy Meander (unseen) | -111.4 ± 57.0 | -28.0 ± 2.5 | -32.2 ± 1.6 | -48.1 |
| HeuristicRed (unseen) | -82.7 ± 27.4 | -50.0 ± 4.0 | -51.7 ± 3.0 | -76.1 |

*Table 1. Mean reward over 100 steps, mean ± standard deviation over 5 training seeds.*

![Penalty of every trained model against the five attackers](results.png)

*Figure 1. The same results for every single model.*

**Noisy attackers.** The mixed agents are about 3 points behind the related specialist on noisy B_line and
4 points on noisy Meander. Comparing every mixed model with every specialist model, the mixed one is better
in 0 of 25 and 2 of 25 pairs. Against the other specialist they are clearly ahead: by 12 points on noisy
B_line (24 of 25 pairs) and 79 points on noisy Meander (25 of 25).

**A new strategy.** Against HeuristicRed the mixed agents beat the B_line specialists by 31 points (24 of
25 pairs) and are about equal to the Meander specialists (11 of 25). In shorter episodes the Meander
specialists are ahead: -8.2 against -10.1 after 30 steps and -16.9 against -18.8 after 50. All mixed and Meander
models beat the rule over 100 steps, but only two of the five B_line specialists do.

**The worst case.** Taking for every model the attacker against which it does worst, the mixed models score
between -49 and -56, the Meander specialists between -46 and -78 and the B_line specialists between -120
and -444. This comparison and the pairs for the noisy attackers were added after the results were known.

**The specialists are not alike.** The Meander specialist beats the rule against all five attackers, for
every seed. The B_line specialist is worse than the rule against both Meander variants, also for every seed.

**Easier for a rule is not easier for an agent.** The rule loses 36% less against noisy B_line than
against B_line and 29% less against noisy Meander than against Meander. The mixed agents gain nothing.
Wolk et al. [6] saw a stronger form of this effect.

**No sign of reward exploits.** The reward was recomputed from the true network state in the 2.3 million steps
of the analysis below. There was no difference, and every successful Impact was charged.

## 5. Why does the B_line specialist fail against Meander?

For this part every model played 200 new episodes per attacker while the true state of the network was
recorded. Numbers are means over the five seeds.

**A shortcut that only works against B_line.** B_line uses a single user host. Leaving it compromised
costs 0.1 per step and restoring it costs 1, so the specialist practically never restores a user host
there (0.02 times per episode). Meander takes over all user hosts. Against it, red holds 3.9 hosts at the same time on
average, besides its foothold, instead of 1.0. Only 10% of the observations the agent gets also occur
against B_line. In this unknown territory the seeds behave very differently: against B_line all five
treat an intruder on the server Enterprise0 at once in at least 93% of the cases, against Meander in 1%, 17%, 19%,
62% and 92%.

**Where the penalty comes from.** The penalty rises from 21.9 to 222.2, and more than half of it (116.6) is
Impact. Meander reached the critical server in 428 of 1000 episodes, and in 304 of these the agent never
restored it afterwards. Against B_line it hardly ever sees that situation (9 of 1000 episodes).

**Testing the explanation.** If the missing clean-up causes the failure, adding it should repair the agent.
The same models played the same episodes again with one change at a time:

| Change of the B_line specialist | Against Meander | Seeds improved | Against B_line |
|---|---|---|---|
| None | -222.2 | | -21.9 |
| Restore user hosts when an intruder is seen | -58.4 | 5 of 5 | -52.6 |
| Restore the critical server when an intruder is seen | -98.4 | 5 of 5 | -20.6 |
| Both rules | -53.1 | 5 of 5 | -52.2 |
| Show the agent at most one compromised user host | -146.7 | 4 of 5 | -21.9 |

*Table 2. Mean reward over 100 steps, 200 episodes per seed.*

Cleaning user hosts removes about three quarters of the penalty against Meander, although the rule never
touches a server. It more than doubles the penalty against B_line, which explains why PPO did not learn it
there. The last row changes only what the agent sees, not what it does. Four seeds improve, but one becomes
much worse (from -118 to -270). In an earlier run with other episodes only three improved. Unfamiliar
observations are part of the explanation, not all of it.

**The other agents.** The mixed agent is not told which attacker it faces, but it restores user hosts 0.01
times per episode against B_line, 4.4 times against Meander and 17.6 times against HeuristicRed. The
Meander specialist cleans up against everyone, also 14.5 times per episode against B_line, which makes it
robust but expensive there.

**How new is HeuristicRed?** Its plan is new, but it also takes over many user hosts, like Meander. Of the
observations the Meander specialist gets against it, 90% also occur against its training attacker. For the
mixed agent it is 77%, for the B_line specialist only 5%. It is a test of a new plan, not of entirely new situations.

## 6. Discussion and limitations

In this experiment mixed training works like an insurance. It costs a few points against an attacker that
resembles a known one, and it prevents a large loss when the guess was wrong. The result does not show that
several attackers are necessary. The Meander specialist was as good against HeuristicRed, and the mixture
helped only against B_line and noisy B_line. A single attacker can be enough if it leads the agent through
a wide range of situations.

The results have clear limits:

- **Only one new strategy**, and it leads to mostly familiar situations (Section 5). The noisy attackers are
  training attackers with random moves. None of the unseen attackers is harder than B_line for the rule, and
  none of them learns.
- **Half the episodes per attacker** may explain the small gap between the mixed agents and the specialists.
  A run with twice the budget was not done. King et al. [7] report the opposite order against Meander, with a
  different agent and training.
- **Five seeds per setup** show large effects but not small ones reliably. No significance test is reported.
- **The interventions** use hand-written rules and cover only the B_line specialist against Meander. Its
  weakness against HeuristicRed was not tested this way.
- **Simulation only.** The network has 13 hosts and one algorithm was tested. Nothing here shows how such an
  agent would perform in a real network.

## 7. Conclusion

A defender trained against two attackers coped with all three unseen attackers, but it was not the best one
against any of them. Its benefit is that it avoids the worst case. The defender trained only on B_line
learned to ignore compromised user hosts, which is cheaper against B_line but leads to the loss of the
critical server against Meander. A score against the training attacker does not reveal this. Agents of this
kind should therefore be tested against attackers they were not trained on, and next to a simple rule.
The next steps are mixed training with a larger budget and attackers that lead to new situations, for example attackers
that learn.

## Reproducibility

Code, configurations, seeds and result files are in this repository; the README lists the commands. Table 1
comes from `results/main.csv`, `results/baselines.csv` and `results/heuristic.csv`, Section 5 from
`results/behaviour.csv`. The trained models are not included.

## References

1. M. Kiely, D. Bowman, M. Standen, C. Moir. On Autonomous Agents in a Cyber Defence Environment. arXiv:2309.07388, 2023.
2. M. Standen, M. Lucas, D. Bowman, T. J. Richer, J. Kim, D. Marriott. CybORG: A Gym for the Development of Autonomous
   Cyber Agents. arXiv:2108.09118, 2021.
3. S. McFadden, M. Foley, E. Bates, I. Tsingenopoulos, S. Vyas, V. Mavroudis, C. Hicks, F. Pierazzi. SoK: The Pitfalls of
   Deep Reinforcement Learning for Cybersecurity. USENIX Security Symposium, 2026. arXiv:2602.08690.
4. M. Foley, C. Hicks, K. Highnam, V. Mavroudis. Autonomous Network Defence using Reinforcement Learning.
   ASIA CCS, 2022. arXiv:2409.18197.
5. M. O. Farooq. Adaptive Cyber Defense Through Hybrid Learning: From Specialization to Generalization. Future Internet
   17, 464, 2025. doi:10.3390/fi17100464.
6. M. Wolk, A. Applebaum, C. Dennler, P. Dwyer, M. Moskowitz, H. Nguyen, N. Nichols, N. Park, P. Rachwalski, F. Rau,
   A. Webster. Beyond CAGE: Investigating Generalization of Learned Autonomous Network Defense Policies.
   arXiv:2211.15557, 2022.
7. I. J. King, B. Bowman, H. H. Huang. Automated Cyber Defense with Generalizable Graph-based Reinforcement Learning
   Agents. arXiv:2509.16151, 2025.
8. H. Emerson, L. Bates, C. Hicks, V. Mavroudis. CybORG++: An Enhanced Gym for the Development of Autonomous Cyber
   Agents. arXiv:2410.16324, 2024.
9. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal Policy Optimization Algorithms.
   arXiv:1707.06347, 2017.
10. A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann. Stable-Baselines3: Reliable Reinforcement
    Learning Implementations. Journal of Machine Learning Research 22(268), 2021.
11. J. Nyberg, P. Johnson. Training Automated Defense Strategies Using Graph-based Cyber Attack Simulations. Workshop on
    SOC Operations and Construction (WOSOC), 2023. arXiv:2304.11084.
