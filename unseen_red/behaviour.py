"""What trained defenders do and why they fail: python -m unseen_red.behaviour CONFIG OUTPUT

Plays episodes with access to the true state of the network and writes one row per model and
attacker. The rows with a `change` repeat the same episodes with one change of the defender:

- restore_users: restore a user host as soon as the defender sees an intruder on it, unless the
  model is already treating a server on which it sees one;
- restore_opserv: the same for the critical server, always;
- restore_both: both rules;
- hide_users: show the model at most one compromised user host. Its actions are not touched.

Columns, means per episode unless stated otherwise:
- `cost_*`: the penalty by source; `cost_impact` is the 10 per step after a successful Impact;
- `mismatches`: steps in which the penalty computed here from the true state differs from the
  reward. More than 0 means that the simulator does not charge what it should;
- `user_restores`: restores of the four user hosts;
- `held_hosts`: hosts with a red session at the same time, without User0, mean over the steps;
- `ent0_response`: share of the steps with a visible intruder on Enterprise0 in which the
  defender removes or restores there;
- `familiar`: share of the steps whose CybORG table (52 bits) also occurs when the model plays
  against the attackers of its own training. The two sides use different episodes;
- `opserv_episodes`, `opserv_abandoned`: number of episodes in which red got onto the critical
  server, and in which the defender never restored it afterwards.
"""

import argparse
import csv
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .evaluate import ModelBlue
from .gym_env import HOSTS, NUM_HOSTS, BlueEnv

from CybORG.Shared.Actions import Impact, Restore  # after unseen_red has set the path

USERS = [HOSTS.index(f"User{i}") for i in range(1, 5)]
SERVERS = [HOSTS.index(name) for name in ("Enterprise0", "Enterprise1", "Enterprise2")]
ENT0, OPSERV = HOSTS.index("Enterprise0"), HOSTS.index("Op_Server0")
FIRST_REMOVE, FIRST_RESTORE = 1 + 2 * NUM_HOSTS, 1 + 3 * NUM_HOSTS
# penalty per step for a host on which red has one of these accounts
PRIVILEGED = {"NetworkService", "vagrant", "root", "SYSTEM", "pi", "www-data"}
COST = np.full(NUM_HOSTS, 0.1)
COST[[*SERVERS, OPSERV]] = 1
COST[HOSTS.index("User0")] = 0


def intruder_seen(observation):
    """Hosts on which the defender's table shows user or privileged access of red."""
    return observation[:4 * NUM_HOSTS].reshape(NUM_HOSTS, 4)[:, 3] == 1


class ChangedBlue:
    """A model with one of the changes described at the top of this file, or with none."""

    def __init__(self, path, change=""):
        self.model, self.change, self.shown_user = ModelBlue(path), change, None

    def get_action(self, observation):
        seen = intruder_seen(observation)
        if self.change == "hide_users":
            observation = self._hide_users(observation, seen)
        action = self.model.get_action(observation)
        if self.change in ("restore_users", "restore_both"):
            busy = any(seen[h] and action in (FIRST_REMOVE + h, FIRST_RESTORE + h)
                       for h in (*SERVERS, OPSERV))
            users = [h for h in USERS if seen[h]]
            if users and not busy:
                action = FIRST_RESTORE + users[0]
        if self.change in ("restore_opserv", "restore_both") and seen[OPSERV]:
            action = FIRST_RESTORE + OPSERV
        return action

    def _hide_users(self, observation, seen):
        if self.shown_user is None or not seen[self.shown_user]:
            self.shown_user = next((h for h in USERS if seen[h]), None)
        observation = observation.copy()
        if self.shown_user is not None:
            for h in USERS:
                if h != self.shown_user:
                    observation[4 * h:4 * h + 4] = 0
                    observation[4 * NUM_HOSTS + h] = 0  # the scan memory
        return observation


def play(env, blue, seed):
    """Play one episode and return the statistics of every step as arrays."""
    observation, _ = env.reset(seed=seed)
    log = {key: [] for key in ("table", "seen", "action", "reward", "held", "privileged", "down")}
    down, done = False, False  # down: the service of the critical server is stopped
    while not done:
        action = blue.get_action(observation)
        log["table"].append(observation[:4 * NUM_HOSTS].astype(np.uint8).tobytes())
        log["seen"].append(intruder_seen(observation))
        observation, reward, _, done, _ = env.step(action)

        held, privileged = np.zeros(NUM_HOSTS, dtype=bool), np.zeros(NUM_HOSTS, dtype=bool)
        for session in env.cyborg.environment_controller.state.sessions["Red"].values():
            host = HOSTS.index(session.host)
            held[host] = True
            privileged[host] |= session.username in PRIVILEGED
        blue_action = env.cyborg.get_last_action("Blue")
        if isinstance(blue_action, Restore) and blue_action.hostname == "Op_Server0":
            down = False
        if (isinstance(env.cyborg.get_last_action("Red"), Impact)
                and env.cyborg.get_observation("Red")["success"] == True):  # noqa: E712 (an enum)
            down = True
        for key, value in (("action", action), ("reward", reward), ("held", held),
                           ("privileged", privileged), ("down", down)):
            log[key].append(value)
    return {key: value if key == "table" else np.array(value) for key, value in log.items()}


def summarise(episodes, familiar_tables):
    """One row of statistics. The columns are described at the top of this file."""
    n = len(episodes)
    action, reward, down, seen, held, privileged = (
        np.concatenate([e[key] for e in episodes])
        for key in ("action", "reward", "down", "seen", "held", "privileged"))
    restores = action >= FIRST_RESTORE
    host_cost = privileged * COST
    expected = -host_cost.sum(axis=1) - 10 * down - restores
    ent0_treated = np.isin(action, (FIRST_REMOVE + ENT0, FIRST_RESTORE + ENT0))
    reached = abandoned = 0
    for e in episodes:
        steps = np.flatnonzero(e["held"][:, OPSERV])
        if len(steps):
            reached += 1
            abandoned += FIRST_RESTORE + OPSERV not in e["action"][steps[0] + 1:]
    others = [h for h in range(NUM_HOSTS) if h not in (*USERS, *SERVERS, OPSERV)]
    return {
        "mean": round(reward.sum() / n, 2),
        "mismatches": int((np.abs(expected - reward) > 0.05).sum()),
        "cost_impact": round(10 * down.sum() / n, 2),
        "cost_restore": round(restores.sum() / n, 2),
        "cost_enterprise": round(host_cost[:, SERVERS].sum() / n, 2),
        "cost_opserv": round(host_cost[:, OPSERV].sum() / n, 2),
        "cost_users": round(host_cost[:, USERS].sum() / n, 2),
        "cost_other": round(host_cost[:, others].sum() / n, 2),
        "user_restores": round(np.isin(action, [FIRST_RESTORE + h for h in USERS]).sum() / n, 2),
        "held_hosts": round(np.delete(held, HOSTS.index("User0"), axis=1).sum(axis=1).mean(), 2),
        "ent0_response": round(ent0_treated[seen[:, ENT0]].mean(), 3) if seen[:, ENT0].any() else "",
        "familiar": round(np.mean([t in familiar_tables for e in episodes for t in e["table"]]), 3),
        "opserv_episodes": reached, "opserv_abandoned": abandoned}


def study(config, setup, training_seed):
    """All rows of one model."""
    path = config["models"].format(setup=setup, seed=training_seed)
    seeds = np.random.SeedSequence(config["seed"]).generate_state(2 * config["episodes"])
    test, reference = np.split(seeds, 2)
    envs = {red: BlueEnv(red, config["steps"]) for red in config["red"]}

    def episodes(red, seeds, change=""):
        return [play(envs[red], ChangedBlue(path, change), int(seed)) for seed in seeds]

    trained_on = config["setups"][setup]
    familiar_tables = {table for red in trained_on for e in episodes(red, reference)
                       for table in e["table"]}
    cases = [(red, "") for red in config["red"]]
    if setup == config["interventions"]["setup"]:
        cases += [(red, change) for red in config["interventions"]["red"]
                  for change in config["interventions"]["changes"]]
    return [{"setup": setup, "training_seed": training_seed, "red": red, "change": change,
             "episodes": config["episodes"],
             **summarise(episodes(red, test, change), familiar_tables)} for red, change in cases]


def main():
    parser = argparse.ArgumentParser(description="Analyse the behaviour of trained models.")
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())

    models = [(setup, seed) for setup in config["setups"] for seed in config["training_seeds"]]
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(study, config, *model) for model in models]
        rows = [row for job in jobs for row in job.result()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows,", sum(row["mismatches"] for row in rows), "reward mismatches")


if __name__ == "__main__":
    main()
