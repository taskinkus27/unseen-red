"""Play the defender by hand: python -m unseen_red.play --help"""

import argparse

import numpy as np

from . import attackers, env
from mini_CAGE.test_agent import Meander_minimal

HELP = """Type an action and a host, for example: analyse ent1
  sleep          do nothing
  analyse HOST   find out whether red has admin access
  decoy HOST     start the next decoy service on the host
  remove HOST    remove red's user access (does not work against admin access)
  restore HOST   reset the host; always works, costs 1
  help, quit
Hosts: def ent0-2 | ophost0-2 opserv | user0-4"""


def parse_action(text, names):
    """Return the number of a blue action such as "restore ent1", or None."""
    name = "_".join(text.lower().split())
    return names.index(name) if name in names else None


def show_observation(blue_obs):
    print(f"  {'host':9}{'activity':10}{'access':10}{'scanned':9}decoys left")
    for host, (activity, access, scan, decoys) in env.describe_observation(blue_obs).items():
        scanned = ("no", "before", "now")[scan]
        print(f"  {host:9}{activity:10}{access:10}{scanned:9}{decoys}")


def ask(names):
    while True:
        try:
            text = input("your action> ").strip()
        except EOFError:
            return None
        if text == "quit":
            return None
        action = parse_action(text, names)
        if action is not None:
            return action
        print(HELP if text == "help" else f"Unknown action: {text!r}. Type help.")


def main():
    parser = argparse.ArgumentParser(description="Play the defender in MiniCAGE by hand.")
    parser.add_argument("--red", choices=["b_line", "meander"], default="b_line")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    sim = env.make_sim()
    red = attackers.RandomStartBLine(args.seed) if args.red == "b_line" else Meander_minimal()
    names = sim.action_mapping
    state, _ = sim.reset()
    total = 0.0
    print(HELP)
    for step in range(1, args.steps + 1):
        print(f"\n=== Turn {step}/{args.steps} | total reward {total:.1f} ===")
        print("What the defender sees:")
        show_observation(state["Blue"])
        action = ask(names["Blue"])
        if action is None:
            break
        red_action = red.get_action(state["Red"]).astype(int)
        state, reward, _, _ = sim.step(
            red_action=red_action, blue_action=np.array([[action]]))
        reward = reward["Blue"].item()
        total += reward
        # update_red reports only failed exploits (-1); every other action counts as 1
        failed = " (failed)" if sim.red_success.item() < 0 else ""
        costs = env.cost_by_source(sim, action)
        print("What really happened (hidden from the defender):")
        print(f"  red did:    {names['Red'][red_action.item()]}{failed}")
        print(f"  red holds:  {env.red_access(sim) or 'only user0'}")
        print(f"  reward:     {reward:.1f}  {costs or ''}")
    print(f"\nTotal reward: {total:.1f}")


if __name__ == "__main__":
    main()
