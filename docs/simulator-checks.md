# Simulator checks

Notes from 2026-12-23 and 2026-12-24, made before any long training. CybORG++ is used at commit
`864f72b` (October 2024). The numbers are preliminary; they are not results of the study.

## 1. Problems found in MiniCAGE

| Problem | Effect | Handling |
|---|---|---|
| The August 2025 update (`88807d7`) counts the state penalty twice, reverses the user-to-enterprise links and breaks the default B_line agent | Wrong rewards; the attack gets stuck | The commit before it is used |
| `remove` and `restore` leak between environments when `num_envs` > 1 | Results depend on the other environments in the batch | `num_envs=1` only (`tests/test_minicage.py`) |
| `remove` or `restore` on one host also undoes red's move of that turn on every other host | The first PPO agent repeated `remove user4` and scored about 0 | Corrected in `unseen_red/env.py` |
| B_line always starts at user1 | One attack path only | `RandomStartBLine` in `unseen_red/attackers.py` |

## 2. MiniCAGE (corrected) against the debugged CybORG

The same defence rules were played in both simulators, each with its own attackers. The rules use
the true state of the network, so differences in the observations play no role. Mean reward over
100 steps ± standard error; 200 episodes in MiniCAGE, about 60 in CybORG.

| Attacker | Defence rule | MiniCAGE | CybORG |
|---|---|---|---|
| B_line | do nothing | -1140 ± 0 | -1144 ± 0 |
| B_line | 10 decoys, then nothing | -960 ± 9 | -119 ± 16 |
| B_line | restore a random host every turn | -813 ± 8 | -267 ± 11 |
| B_line | remove when red has user access | -1140 ± 0 | -1007 ± 15 |
| B_line | restore only servers red holds | -58 ± 0 | -105 ± 0 |
| B_line | restore any host red holds | -53 ± 0 | -54 ± 0 |
| Meander | do nothing | -1063 ± 2 | -977 ± 9 |
| Meander | 10 decoys, then nothing | -814 ± 10 | -329 ± 25 |
| Meander | restore a random host every turn | -552 ± 8 | -246 ± 5 |
| Meander | remove when red has user access | -1061 ± 2 | -703 ± 27 |
| Meander | restore only servers red holds | -78 ± 0 | -116 ± 0 |
| Meander | restore any host red holds | -49 ± 0 | -51 ± 0 |

Without a defence the two agree for B_line; with a defence they do not. Differences seen in turn-by-turn traces:

- After a failed exploit, CybORG's B_line goes back several steps. MiniCAGE's version tries again at once,
  so decoys hardly slow it down.
- In CybORG blue acts before red. A `remove` can therefore stop red before it escalates, unless the
  exploit gave admin access directly.
- In CybORG user access to an enterprise server costs 1 per turn. MiniCAGE charges it only for
  some exploits, even with `remove_bugs=True`.

## 3. Problem found in the debugged CybORG

After `opserv` has been restored once, later Impact actions succeed but no longer cost 10 per turn.
One restore in the first turn changes the score of an otherwise inactive defender from -1144 to
-285 (B_line) and from -977 to -327 (Meander).

Cause: CybORG stores the process number of a service as `process` but reads it as `PID` when it backs
up and restores a host. The restored service has no process number, so Impact cannot stop it.
Corrected in `unseen_red/cyborg.py`; the comparison in Section 2 was made before the correction.
