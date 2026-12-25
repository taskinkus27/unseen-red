# Stage 0 — Literature notes

Research question: *Does a PPO blue agent trained against several scripted attackers
(B_line + Meander) defend better against a never-seen attacker than an agent trained
against a single attacker?*

Notes written 2026-12-23, extended 2026-12-24 (Section 1b) and 2026-12-25 (Section 1c) after the experiments. Each entry says how it was read:
**[full]** = relevant sections read directly, **[partial]** = HTML read by a fetch tool,
figures not seen, **[snippet]** = only search-result text, not verified.

## 1. Directly relevant work

### Wolk et al., 2022 — "Beyond CAGE" (arXiv 2211.15557, NeurIPS 2022 RL4RealLife workshop) [full for §5.3 and App. A.1]
- CybORG CAGE 2, PPO variants (ensembles, transfer learning, HPPO, Optuna-tuned PPO).
- Most models were trained on a **mixture** of B_line and Meander (Tuned PPO: 50/50).
- Unseen attacker (§5.3): **RandomMeander**, Meander allowed to re-exploit any known host,
  including ones it already holds. Evaluated over 1000 episodes of length 100.
- Result (Table 5): scripted baselines score *better* against RandomMeander (it wastes turns),
  but almost all RL agents score *worse*: −30 % to −38 % for the ensembles and transfer learning,
  −64.5 % for Tuned PPO, while HPPO improves by 27 %. In absolute terms this is about 7 reward points.
- **Gap for us:** there is no controlled single-vs-mixed comparison; every model was trained on
  both attackers (most on a mixture, the transfer learning model on one after the other). The number of training seeds is not reported; the CIs (±0.59 to ±1.63) come from a fixed
  evaluation seed. The authors note high seed sensitivity in CybORG (App. A.1).

### King, Bowman & Huang, 2025 — graph-based generalizable agents (arXiv 2509.16151, preprint) [partial]
- CAGE 2 (plus Yawning Titan and CAGE 4), PPO with GCN actor/critic.
- Default training: attacker chosen uniformly per episode (B_line or Meander).
- **Single-attacker condition:** a Meander-only agent, tested on both attackers. Its Meander score
  was reported as "slightly lower" than the mixed-trained agent. A B_line-only agent is not
  described.
- **Unseen attackers:** "Sleepy-B-Line" and "Sleepy-Meander", which take a no-op 50 % of the time.
- **Gap for us:** single-vs-mixed results are figures only, with no numbers in the text. The seed count
  is not stated. The meaning of ± is unclear. The architecture is a GNN, not an MLP.
- Closest prior design to ours. Important caveat: a no-op-noise attacker is mostly a *slower*
  attacker, so it may be easier, not harder (their own agent scored ~50 % better against it).

### Morris, Procter & Wallbank, 2025 — "Evaluating RL Agents for Autonomous Cyber Defence" (Applied AI Letters, e125) [snippet]
- A test-and-evaluation process covering performance, resilience and generalisability. CybORG is
  used for the low-fidelity part.
- Reportedly trains on Meander and uses B_line as the unseen attacker. **Not verified:** the publisher
  page returned 403.

## 1b. Added on 2026-12-24

Found in a second search, after the experiments were finished. Read as PDF text, relevant sections only.

### McFadden et al., 2026 — "SoK: The Pitfalls of Deep RL for Cybersecurity" (USENIX Security 2026, arXiv 2602.08690) [full for §6.4, §8.3, App. B]
- **The closest work to ours, and missed in the first search.** Its case study trains SB3 PPO on B_line, Meander or both
  in MiniCAGE, 2.5 million steps, and tests each on both attackers. The paper states 20 agents for another experiment but not
  for this table; the released code uses 20.
- Table 3, mean score with 95% CI:

| Trained on | against B_line | against Meander |
|---|---|---|
| B_line | -19.0 (-20.9, -17.2) | -104.1 (-120.7, -87.6) |
| Meander | -79.0 (-97.2, -60.9) | -61.0 (-74.7, -47.3) |
| Both | -40.2 (-47.1, -33.4) | -79.2 (-86.5, -71.9) |

- Same order as in our Table 1: the mixed agent lies between the two specialists. The gaps differ. Their mixed agent is
  much further behind the B_line specialist than ours, and their Meander specialist is weaker against Meander.
- **What it does not do:** no attacker is new to all setups, there is no scripted baseline in this comparison, and the
  behaviour is not analysed. It is an illustration of a pitfall (fixed attackers), not a study of the question.
- The paper reviews 66 papers. Its checklist (several seeds, confidence intervals, convergence, comparison with simple
  methods, changing attackers) is a good test for our report. We lack confidence intervals.
- Its released code no longer has the `remove`/`restore` error or the double penalty that we found in other MiniCAGE
  versions. This was checked by reading the code, not by running it.

### Foley et al., 2022 — "Autonomous Network Defence using RL" (ASIA CCS, arXiv 2409.18197) [full for §3.3 and §4]
- PPO with curiosity, one sub-agent per attacker, and a controller that picks one. CAGE 1 winner.
- Table 2 (B_line / Meander): B_line defence -10.80 / -61.05, Meander defence -38.52 / -7.06, hierarchy -11.01 / -5.84.
- They already note that the agent trained on Meander is the better one on average. No agent is trained on a mixture,
  the number of seeds is not stated, and the attackers are not new.

### Farooq, 2025 — "Adaptive Cyber Defense Through Hybrid Learning" (Future Internet 17, 464) [full for §5 and §6]
- CybORG, RL followed by supervised learning on the best episodes. Table 6, RL only, 100 steps (B_line / Meander): trained
  on B_line -52 / -85, trained on Meander -67 / -58. The best general agent scores -44 / -49.
- 2000 training episodes, 100 test episodes. The number of training seeds is not stated. Unseen attackers are named as
  future work.

### Nyberg & Johnson — message-passing defender (arXiv 2407.05775) [partial]
- Trained only on Meander, because it "provided more varied observations than the B-Line agent"; B_line was kept for the
  test. This is the same argument as our explanation for the Meander specialist, but it is not tested there.
- The topic is new network structures; the results are averaged over both attackers.

### Learned attackers [partial]
- **Potteiger et al.** (arXiv 2610.25420): attackers learned with new actions in CAGE 2. The defender KEEP falls from -42 on
  the original network to between -392 and -894, and recovers after further training on a mix that includes B_line and Meander.
- **Palmer et al.** (arXiv 2501.19206): attackers and defenders learn best responses to each other in turn, on CAGE 2.
- **Masukawa et al.** (arXiv 2608.04317): a language model writes attacks that break four CAGE 4 defenders. They criticise
  that defenders are tested almost only against fixed scripted attackers. That applies to our study too.

### How to evaluate [partial]
- **Hicks et al.** (arXiv 2604.08805): recommendations from a workshop, among them several training seeds with confidence
  intervals, and looking at behaviour instead of the reward alone.
- **Rice et al.** (arXiv 2611.14068): an audit of CAGE 4 scores, with simulator properties that change what a score means.

## 1c. Added on 2026-12-25

From a third, larger search done with an AI research tool. Only what is marked as checked was compared with the source.

- **Nyberg & Johnson, 2023** (WOSOC, arXiv 2304.11084) [checked: §V-B, §VI-B]. PPO defenders trained on one of four scripted attackers or
  on a per-episode mixture, three seeds, own attack-graph simulator. The specialist for the breadth-first attacker was
  significantly worse against the others. Averaged over all attackers, the other policies did not differ significantly. This is close to our finding that
  the choice of the training attacker matters. All test attackers were known to the mixture.
- **Mujtaba et al., 2026** (arXiv 2610.33234) [checked: §4.5]. Modified CAGE 2, five seeds, tested on three B_line variants that no
  defender had trained on. The training attackers are not varied.
- **Kunz et al., 2022** (arXiv 2304.11052) [checked: Table 5]. An attacker trained in a network without a defender is then used against two
  differently trained defenders. A precedent for our neutral learned attacker.
- **Galinkin et al., 2024** (arXiv 2412.01542) [checked]. All setups get 3500 steps; they note that the mixed agent saw fewer episodes of
  each attacker. The effect is not separated.
- **Vinitsky et al., 2020** (arXiv 2008.01825) [checked: H4]. The same concern for populations of adversaries in robot control.
- **Colas et al., 2019** (arXiv 1904.06979) [checked: §4]. Recommends Welch's t-test and advises against the bootstrap test below 50 seeds.
- **Blazevic et al., 2026** (MILCOM) and **Limanta et al., 2026** (GameSec): defenders trained against pools of opponents. Full
  texts **not available to us yet**. The first one is in CAGE 2 and could already contain a part of our plan.

## 2. Related directions (not read in depth) [snippet]
- **Adversarial/learned attackers**: RL defenders trained on scripted red agents degrade against
  learned red agents (cited in Beyond CAGE §5.3; also an Edinburgh MSc project). This is out of scope for us.
- **Survey:** Palmer et al., "Deep RL for Autonomous Cyber Defence: A Survey" (arXiv 2310.07745).

## 3. Environment paper

### Emerson, Bates, Hicks & Mavroudis, 2024 — CybORG++ (arXiv 2410.16324) [partial]
- Introduces MiniCAGE and a debugged CAGE 2.
- Fidelity check: only summed episode reward, 6 scripted attacker/defender pairs, 500 × 100-step
  episodes each. Pearson r = 1.00. There is no state- or observation-level equivalence check.
- **No RL training experiments and no cross-attacker evaluation.**
- Bugs listed: decoy mislabelling (Vsftpd/Apache), non-removable Femitter decoy, hosts not
  exploitable by valid exploits, exploit reward only triggered by some exploit types, and reduced
  exploit detection on some hosts.

## 4. What is missing (our contribution)
*Updated 2026-12-24.* The comparison of single and mixed training is **not new**: Nyberg and Johnson (2023) and McFadden et al.
(2026) did it before.
What we did not find elsewhere is the test on attackers that are new to all setups, combined with an explanation of the
failure by changing one behaviour at a time. We found no study that does all of the following together:
1. trains single-attacker (B_line-only, Meander-only) and mixed agents under the **same budget and
   hyperparameters**,
2. uses **multiple training seeds** and reports mean ± std across them,
3. evaluates on a held-out attacker that was not used for training *or* tuning,
4. compares against scripted baselines on the same held-out attacker.

This is a careful controlled study, not a new method. The claim should be framed that way.

## 5. Implications for our design
- The unseen attacker's difficulty must be measured. Noise can make an attacker *slower*, which
  makes it easier (King et al.; scripted baselines in Wolk et al.). Report baselines against it and
  use a normalised score, not only raw reward.
- Expect high seed variance (Wolk et al. App. A.1). 5 seeds is the minimum; report the spread.
- Mixed training sees each attacker half as often at the same budget. This is part of the
  comparison, not a confound, but it must be stated.

## Sources
- https://arxiv.org/abs/2211.15557
- https://arxiv.org/abs/2509.16151
- https://arxiv.org/abs/2410.16324
- https://research-information.bris.ac.uk/en/publications/evaluating-reinforcement-learning-agents-for-autonomous-cyber-def/
- https://arxiv.org/abs/2409.18197
- https://arxiv.org/abs/2602.08690 and https://github.com/alan-turing-institute/DRL4Sec-Pitfalls
- https://doi.org/10.3390/fi17100464
- https://arxiv.org/abs/2407.05775
- https://arxiv.org/abs/2304.11084
- https://arxiv.org/abs/2610.33234
- https://arxiv.org/abs/2304.11052
- https://arxiv.org/abs/2412.01542
- https://arxiv.org/abs/2008.01825
- https://arxiv.org/abs/1904.06979
- https://doi.org/10.1109/milcom67113.2026.11819951
- https://doi.org/10.1007/978-3-032-40367-4_25
- https://arxiv.org/abs/2610.25420
- https://arxiv.org/abs/2501.19206
- https://arxiv.org/abs/2608.04317
- https://arxiv.org/abs/2604.08805
- https://arxiv.org/abs/2611.14068
- https://arxiv.org/abs/2310.07745
