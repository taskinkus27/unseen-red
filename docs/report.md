# Does training against several attackers help a PPO network defender against an unseen one?

## Abstract

Reinforcement learning agents that defend a computer network are usually trained and tested against
the same scripted attackers. I compare three ways to train a PPO defender in CAGE Challenge 2:
against the attacker B_line only, against Meander only, and against a mixture of both. All setups use
the same budget and the same hyperparameters, with five training seeds each. The agents are then tested
against three attackers that were not used for training or tuning: noisy versions of B_line and Meander, and
HeuristicRed, a scripted attacker with a different plan.
Mixed training was not the best choice against any of them. Against the noisy attackers, the agent that had trained on
the related attacker scored 3 to 4 points better; against HeuristicRed the mixed agent and the Meander specialist
were about equal (-52 and -50), and to both of them most situations in these episodes were familiar. But mixed training avoided the failure of the B_line specialist,
which lost 111 points against noisy Meander where the mixed agent lost 32 and a simple rule lost 48.
An analysis of the agents' behaviour traces this failure to a shortcut that pays off against B_line
and fails against Meander. Training on Meander alone was nearly as robust as the mixture, so which attacker
is used may matter as much as how many.

## 1. Introduction

An automated defender is only useful if it also works against attackers that its designers did not
have in mind. An agent trained by reinforcement learning optimises its reward against the attackers
in its simulator, and nothing in that objective asks for behaviour that would be sensible against
others. An obvious remedy is to train against more than one attacker. This report asks how much that helps:

> Does a defender trained against several attackers cope better with an attacker it has never seen
> than a defender trained against a single one?

The contribution is a controlled comparison, not a new method. The training setups differ only in the
attackers, every setup is trained with several seeds, and the unseen attackers are kept out of training
and tuning. A second part looks at what the agents do, and tests the explanation for the main failure
by changing one behaviour at a time.

## 2. Background and related work

**CAGE Challenge 2** [1] is a defence scenario in the CybORG simulator [2]. The network has 13 hosts in
three subnets: user hosts, enterprise servers with the defender's own host, and an operational subnet with
one critical server. The attacker, called red, starts with a permanent foothold on one user host. The
defender, called blue, acts once per step. It can analyse a host, place a decoy service, remove
an attacker with user-level access, or restore a host to a clean state. Blue is only ever penalised:

| Event | Penalty |
|---|---|
| Compromised user host or operational host, per step | 0.1 |
| Compromised enterprise server or critical server, per step | 1 |
| Service on the critical server stopped (Impact), per step until it is restored | 10 |
| Restoring a host | 1 |

**Generalisation in CAGE 2.** Wolk et al. [3] test PPO variants against RandomMeander, a version of
Meander that may attack hosts again. Scripted baselines did better against it than against Meander, but nearly
all of their learned agents did worse. Their agents were trained on both attackers, mixed or in turn, so
the effect of the mixture itself was not isolated. King et al. [4] train a graph-based agent on both
attackers and test it against "sleepy" attackers that skip half of their turns. They also train
agents against a single attacker, but report that comparison only as a figure. In their work the Meander-only agent was slightly worse
against Meander than the agent trained on both. Morris et al. [5] propose an evaluation process for
CAGE 2 agents that includes conditions not seen during training. I found no study that compares single and
mixed training under one budget, with several training seeds and numbers for held-out attackers.

## 3. Method

### 3.1 Simulator

Training and evaluation use the debugged CybORG from CybORG++ [6]. Its fast reimplementation,
MiniCAGE, was tried first and rejected. The first PPO agent scored almost 0 there by exploiting a bug:
removing any host also undid the attacker's move of that turn everywhere else. After that was
corrected, the two simulators still disagreed as soon as a defender acted. Against B_line, a defender that places
ten decoys and then waits scored -960 in MiniCAGE and -119 in CybORG.

The debugged CybORG had a problem of its own. Once the critical server had been restored, later
Impact actions were no longer penalised. This is corrected in this project. All checks are described in
[simulator-checks.md](simulator-checks.md).

### 3.2 Interface of the defender

The agent sees 78 numbers: the 52 of the official CAGE 2 table (recent activity and level of access per
host), a scan memory per host and the number of decoys left per host. It chooses one of 53 actions: do
nothing, or analyse, place a decoy on, remove from or restore one of the 13 hosts. The type of
decoy follows a fixed order. The official interface has 52 observations and 145 actions, so the scores
here are not directly comparable with work that uses it.

### 3.3 Attackers

- **B_line** goes straight for the critical server through one user host and two enterprise servers.
- **Meander** takes over the hosts of one subnet after another before it moves on.
- **Noisy B_line** and **noisy Meander** are the unseen attackers. In 30% of their turns they make a random
  valid move instead of the planned one; the plan then continues where it stopped.
- **HeuristicRed** is an unseen attacker with a plan of its own. It picks a random known host and takes it over
  completely, from the scan to full access, before it picks the next one. It comes with CybORG, so its plan was not
  designed for this study.

The original HeuristicRed could not be used unchanged. Against the random defender it stopped with an error in 59 of 150
episodes, because it had no target left or because a scan failed. It now gives up a target after a failed scan and
starts over when no target is left. A third rule was added because it could repeat failing moves on the critical
server without end: after a failed exploit it gives up that server like any other host. These changes were made and
fixed before any trained agent was tested against it.

Noise makes an attacker less predictable, but it also costs turns. The scripted baselines show that
both noisy attackers are easier than the originals. For the rule-based defender, HeuristicRed lies between Meander
and B_line:

| Mean reward, 100 steps | B_line | Meander | Noisy B_line | Noisy Meander | HeuristicRed |
|---|---|---|---|---|---|
| Do nothing | -1143.8 | -981.3 | -1070.6 | -800.3 | -1045.6 |
| Random actions | -923.8 | -667.3 | -789.7 | -486.0 | -667.3 |
| Rule-based | -104.4 | -67.8 | -66.7 | -48.1 | -76.1 |

The rule-based defender restores every host on which it sees an intruder. Raw scores must therefore be
compared with the score of the rule against the same attacker, not across attackers.

### 3.4 Training

The defenders are trained with PPO [7] as implemented in Stable-Baselines3 [8], with its default
hyperparameters and network (two hidden layers of 64 units), 8 parallel environments, scaled rewards
and episodes of 100 steps. Each training lasts 1 million steps. In the mixed setup, one of the two
attackers is drawn with equal probability for every episode, and the agent is not told which. A mixed agent
therefore meets each attacker in about half as many episodes as a specialist does.

The training length was chosen from the learning curves of one exploratory seed that is not part of the
results. The unseen attackers played no role in that choice, and the training script refuses to use them.

### 3.5 Evaluation

Each of the 15 models plays 1000 episodes of 100 steps against each attacker, always taking its most
likely action. The episodes start from the same random seeds for all models and for the baselines. The
unit of analysis is the trained model: tables give the mean and the standard deviation of the five
seed means. This plan was written down before the results were seen. It was not registered publicly.

HeuristicRed was added after the results against the other four attackers were known, to test a new strategy. The same models
were used, and the same plan was written down again before they met it.

## 4. Results

### 4.1 Training

All 15 trainings improve quickly and change little in the second half (Figure 1). No seed collapsed. Against
Meander, the mixed agents stay somewhat above the penalty of the specialists until the end.

![Learning curves of the 15 trainings](curves.png)

*Figure 1. Mean penalty of the training episodes in blocks of 50,000 steps, one line per seed.*

### 4.2 Seen and unseen attackers

| Attacker | B_line only | Meander only | Mixed | Rule-based |
|---|---|---|---|---|
| B_line | -22.4 ± 3.4 | -63.8 ± 14.9 | -26.2 ± 3.5 | -104.4 |
| Meander | -211.2 ± 136.2 | -26.5 ± 1.3 | -32.4 ± 4.6 | -67.8 |
| Noisy B_line (unseen) | -24.3 ± 1.3 | -39.1 ± 6.8 | -27.1 ± 0.8 | -66.7 |
| Noisy Meander (unseen) | -111.4 ± 57.0 | -28.0 ± 2.5 | -32.2 ± 1.6 | -48.1 |
| HeuristicRed (unseen) | -82.7 ± 27.4 | -50.0 ± 4.0 | -51.7 ± 3.0 | -76.1 |

*Table 1. Mean reward over 100 steps, mean ± standard deviation over 5 training seeds.*

![Penalty of every trained model against the five attackers](results.png)

*Figure 2. The same results for every single model.*

**Mixed training against the related specialist.** On both noisy attackers the mixed agents are slightly
behind the specialist that trained on the original version: by about 3 points on noisy B_line and 4 points on
noisy Meander. Comparing every mixed model with every specialist model, the mixed one is better in
0 of 25 and in 2 of 25 pairs. This comparison of pairs was added after the results were known.

**Mixed training against the other specialist.** Here the mixed agents are clearly ahead: by 12 points on
noisy B_line (24 of 25 pairs) and by 79 points on noisy Meander (25 of 25 pairs).

**A new strategy.** HeuristicRed follows a different plan than both training attackers. The mixed agents beat the B_line specialists
by 31 points (24 of 25 pairs) and are about equal to the Meander specialists (better in 11 of 25 pairs). In shorter
episodes the Meander specialists are ahead: -8.2 against -10.1 after 30 steps and -16.9 against -18.8 after 50. All five mixed models
and all five Meander specialists beat the rule-based defender over 100 steps, but only two of the five B_line specialists do. All
trained agents lose more against HeuristicRed than against the attackers they were trained on.

**The worst case.** Taking for every model the attacker against which it does worst, the mixed models score between
-49 and -56, the Meander specialists between -46 and -78 and the B_line specialists between -120 and -444. This comparison was added after
the results were known, and it includes the training attackers.

**The two specialists are not alike.** The Meander specialist beats the rule-based defender against all
five attackers. The B_line specialist is worse than the rule against both Meander variants, for every one
of its five seeds. Noisy Meander reaches the critical server in 23.9% of its episodes, against 0.9%
for the mixed agents. Against the Meander specialist it never does.

**An easier attacker is not easier for a trained agent.** The rule-based defender loses 36% less
against noisy B_line than against B_line and 29% less against noisy Meander than against Meander. The mixed
agents gain nothing: -27.1 against -26.2, and -32.2 against -32.4. Wolk et al. [3] saw a stronger form of
this effect with RandomMeander.

### 4.3 Do the agents exploit the simulator?

An earlier agent did (Section 3.1), so the reward was recomputed from the true state of the network in
every step of the behaviour analysis below. In 2.3 million steps there was no difference, and every successful
Impact was charged.

## 5. Why does the B_line specialist fail against Meander?

For this part, every model played 200 new episodes per attacker while the true state of the network was
recorded. Numbers are means over the five seeds, per episode.

### 5.1 Where the penalty comes from

| B_line specialist against | Total | Impact | Enterprise servers | User hosts | Restores | Critical server |
|---|---|---|---|---|---|---|
| B_line | 21.9 | 1.3 | 5.9 | 9.8 | 4.7 | 0.2 |
| Meander | 222.2 | 116.6 | 40.8 | 33.3 | 18.4 | 12.8 |

More than half of the penalty against Meander comes from Impact. Meander reached the critical server in 428 of
1000 episodes, and in 304 of these the agent never restored the server afterwards. During training
the agent hardly ever saw that situation: against B_line it occurs in 9 of 1000 episodes.

### 5.2 A shortcut that only works against B_line

Against B_line, the specialist practically never restores a user host (0.02 times per episode). That is cheaper
there. B_line uses a single user host, leaving it compromised costs 0.1 per step, and a restore costs
1. When the agent is forced to restore user hosts, its penalty against B_line rises from 21.9 to 52.6.

Meander, however, takes over all user hosts. Against it, red holds 3.9 hosts at the same time on average, besides its
permanent foothold; against B_line it holds 1.0. The agent is then in unknown territory. Only 10% of the
observations it gets also occur when it plays against B_line. For the Meander specialist the opposite step is small:
93% of what it sees against B_line is familiar.

The agents react to this in different ways. Against B_line all five treat an intruder on the server
Enterprise0 at once in at least 93% of the cases. Against Meander the five seeds do so in 1%, 17%, 19%, 62% and 92% of
the cases. The large spread between the seeds in Table 1 fits this picture: training on B_line leaves the behaviour
in such states undetermined.

### 5.3 Testing the explanation

If the missing clean-up causes the failure, adding it should repair the agent. The same models played the same
episodes again with one change at a time:

| Change of the B_line specialist | Against Meander | Seeds improved | Against B_line |
|---|---|---|---|
| None | -222.2 | | -21.9 |
| Restore user hosts when an intruder is seen | -58.4 | 5 of 5 | -52.6 |
| Restore the critical server when an intruder is seen | -98.4 | 5 of 5 | -20.6 |
| Both rules | -53.1 | 5 of 5 | -52.2 |
| Show the agent at most one compromised user host | -146.7 | 4 of 5 | -21.9 |

*Table 2. Mean reward over 100 steps, 200 episodes per seed.*

Cleaning user hosts removes about three quarters of the penalty against Meander, although this rule never touches
a server. The same rule more than doubles the penalty against B_line, which explains why PPO did not learn it there.

The last row tests a narrower idea: that the agent is confused by the unfamiliar pattern of several compromised user hosts.
Its actions are not changed; it only sees fewer of the compromised hosts. The result is mixed. Four seeds
improve, but one becomes much worse (from -118 to -270). In a first run with other episodes only three seeds
improved. Unfamiliar observations are part of the explanation, not all of it.

### 5.4 What the mixed agent does

The mixed agent is not told which attacker it faces, but its behaviour differs between them. It restores
user hosts 0.01 times per episode against B_line and 4.4 times against Meander. Against noisy B_line, noisy Meander and
HeuristicRed the numbers are 3.7, 8.0 and 17.6. The Meander specialist cleans up against everyone, 14.5 times per episode against
B_line, which makes it robust but expensive there.

The mixed agent fails rarely. Red reached the critical server in 78 of 5000 episodes, and in 69 of
them the agent restored it later.

### 5.5 How new is HeuristicRed to the defenders?

| Against HeuristicRed | B_line only | Meander only | Mixed |
|---|---|---|---|
| Observations that also occur against the training attackers | 5% | 90% | 77% |
| Hosts held by red at the same time, without the foothold | 3.7 | 0.7 | 0.9 |
| User hosts restored per episode | 0.8 | 14.1 | 17.6 |
| Episodes in which red reached the critical server | 75 of 1000 | 0 of 1000 | 16 of 1000 |

The plan of HeuristicRed is new, but its effect on the network resembles that of Meander: it also takes over
many user hosts. A defender that cleans up early keeps the network in states that it knows from Meander. This probably
explains why the Meander specialists do so well. The B_line specialists are again in unknown territory. In 65 of the 75
episodes in which they lost the critical server, they never restored it afterwards.

HeuristicRed is therefore a test of a new plan, but not of entirely new situations.

## 6. Discussion and limitations

In this experiment, mixed training works like an insurance. It costs a few points against an attacker that
resembles a known one, and it prevents a large loss when the guess was wrong. This also held against an attacker with a
different plan. If the attacker is known, a specialist is slightly better.

The result does not show that several attackers are necessary. The Meander specialist was as good as the mixed agent against
HeuristicRed and beat the rule against every attacker. A single attacker can be enough if it leads
the agent through a wide range of situations. Which attacker is used may matter as much as how many.
Compared with the Meander specialist, the mixture helped only against B_line and noisy B_line.

The results have clear limits:

- **Only one new strategy.** The noisy attackers are training attackers with random moves, and for the mixed
  agent both originals were part of its training. Only HeuristicRed has a different plan. It uses the same kinds of
  moves as the others, was changed in three rules to last an episode (Section 3.3), and leads to situations that
  mostly also occur against Meander (Section 5.5).
- **No unseen attacker is harder than B_line** for the rule-based defender. The study says nothing about stronger ones.
- **The failure was explained only for Meander.** Why the B_line specialists do poorly against HeuristicRed was not tested
  with interventions.
- **Half the episodes per attacker.** This may explain the small gap between the mixed agents and the specialists. A run
  with twice the budget would test that; it was not done. King et al. [4] report the opposite order against
  Meander, with a different agent and training.
- **Five seeds per setup** show large effects but not small ones reliably. No significance test is reported.
- **The interventions** were done only for the B_line specialist, and the added rules are hand-written.
- **Simulation only.** The attackers follow scripts, and the network has 13 hosts. Nothing here shows how such an agent
  would perform in a real network.

## 7. Conclusion

A defender trained against two attackers coped with all three unseen attackers, one of them with a new strategy, but it
was not the best one against any of them.
The benefit of the mixture is that it avoids the worst case. The defender trained only on B_line learned to
ignore compromised user hosts, which is cheaper against B_line but leads to the loss of the critical server against
Meander. A score against the training attacker does not reveal this. Agents of this kind should therefore be
tested against attackers they were not trained on, and next to a simple rule.

Two next steps follow from the limits above: mixed training with a larger budget, and stronger attackers that lead
to new situations, for example attackers that learn.

## Reproducibility

Code, configurations, seeds and result files are in this repository; the README lists the commands. Table 1 comes from
`results/main.csv`, `results/baselines.csv` and `results/heuristic.csv`, Section 5 from `results/behaviour.csv`, Figure 1 from
`results/curves.csv`. The trained models are not included.

## References

1. M. Kiely, D. Bowman, M. Standen, C. Moir. On Autonomous Agents in a Cyber Defence Environment. arXiv:2309.07388, 2023.
2. M. Standen, M. Lucas, D. Bowman, T. J. Richer, J. Kim, D. Marriott. CybORG: A Gym for the Development of Autonomous
   Cyber Agents. arXiv:2108.09118, 2021.
3. M. Wolk, A. Applebaum, C. Dennler, P. Dwyer, M. Moskowitz, H. Nguyen, N. Nichols, N. Park, P. Rachwalski, F. Rau,
   A. Webster. Beyond CAGE: Investigating Generalization of Learned Autonomous Network Defense Policies.
   arXiv:2211.15557, 2022.
4. I. J. King, B. Bowman, H. H. Huang. Automated Cyber Defense with Generalizable Graph-based Reinforcement Learning
   Agents. arXiv:2509.16151, 2025.
5. Morris, Procter, Wallbank. Evaluating Reinforcement Learning Agents for Autonomous Cyber Defence. Applied AI
   Letters 6(3), 2025. doi:10.1002/ail2.125. Only the abstract was available to me.
6. H. Emerson, L. Bates, C. Hicks, V. Mavroudis. CybORG++: An Enhanced Gym for the Development of Autonomous Cyber
   Agents. arXiv:2410.16324, 2024.
7. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal Policy Optimization Algorithms.
   arXiv:1707.06347, 2017.
8. A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann. Stable-Baselines3: Reliable Reinforcement
   Learning Implementations. Journal of Machine Learning Research 22(268), 2021.
