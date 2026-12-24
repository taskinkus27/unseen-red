"""Figures and main table: python -m unseen_red.plot

Reads results/*.csv, writes docs/results.png and docs/curves.png, prints the table.
"""

import csv
from statistics import mean, stdev

import matplotlib.pyplot as plt

STEPS = "100"
REDS = {"b_line": "B_line", "meander": "Meander",
        "noisy_b_line": "Noisy B_line (unseen)", "noisy_meander": "Noisy Meander (unseen)",
        "heuristic": "HeuristicRed (unseen)"}
SETUPS = {"b_line": ("B_line only", "#257de0"), "meander": ("Meander only", "#f47230"),
          "mixed": ("Mixed", "#00b894")}
LABELS = ("B_line", "Meander", "both (mixed)")
SHIFTS = (-0.2, 0.2, 0, -0.2, 0.2)  # up or down, so that no seed hides another
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def read(path):
    with open(path, newline="") as file:
        return [row for row in csv.DictReader(file) if row["steps"] == STEPS]


def seed_means(rows, red, setup):
    """Mean reward of every model of a setup, one per training seed."""
    values = [float(row["mean"]) for row in rows
              if row["red"] == red and f"/{setup}_s" in row["blue"]]
    assert len(values) == 5, (red, setup, len(values))
    return values


def print_table(models, rule):
    print("| Attacker |", " | ".join(name for name, _ in SETUPS.values()), "| Rule-based |")
    print("|---" * (len(SETUPS) + 2) + "|")
    for red, name in REDS.items():
        cells = [seed_means(models, red, setup) for setup in SETUPS]
        print(f"| {name} |", " | ".join(f"{mean(c):.1f} ± {stdev(c):.1f}" for c in cells),
              f"| {rule[red]:.1f} |")


def draw(models, rule, path):
    figure, axes = plt.subplots(len(REDS), 1, figsize=(7.5, 7.9), sharex=True,
                                layout="constrained")
    for axis, (red, title) in zip(axes, REDS.items()):
        axis.set_title(f"Attacker: {title}", loc="left", fontsize=10, fontweight="bold")
        line = axis.axvline(-rule[red], color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)),
                            zorder=2)
        for y, (setup, (_, color)) in enumerate(SETUPS.items()):
            costs = [-value for value in seed_means(models, red, setup)]
            dots = axis.scatter(costs, [y + shift for shift in SHIFTS], s=45, color=color, edgecolor="white",
                                linewidth=1.2, zorder=3)
            bar = axis.scatter(mean(costs), y, s=480, marker="|", color=INK, linewidth=2, zorder=2.5)
        axis.set_yticks(range(len(SETUPS)), [f"Trained on {label}" for label in LABELS])
        axis.set_ylim(len(SETUPS) - 0.4, -0.6)
        axis.set_xscale("log")
        axis.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
        axis.minorticks_off()
        axis.set_xlim(17, 520)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
    axes[-1].set_xlabel("Penalty over 100 steps, log scale (lower is better)")
    figure.legend([dots, bar, line], ["one training seed", "mean of 5 seeds", "rule-based defender"],
                  loc="outside upper left", ncols=3, frameon=False)
    dots_key = figure.legends[0].legend_handles[0]
    dots_key.set_color(MUTED)  # the key stands for all three colours
    figure.savefig(path, dpi=200, facecolor="white")


def draw_curves(path):
    with open("results/curves.csv", newline="") as file:
        rows = [row for row in csv.DictReader(file) if int(row["steps"]) <= 1_000_000]
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True, layout="constrained")
    for axis, red in zip(axes, ("b_line", "meander")):
        for setup, (name, color) in SETUPS.items():
            for number, seed in enumerate(("100", "200", "300", "400", "500")):
                points = [(int(row["steps"]) / 1e6, -float(row["mean"])) for row in rows
                          if (row["red"], row["setup"], row["training_seed"]) == (red, setup, seed)]
                if points:
                    axis.plot(*zip(*points), color=color, linewidth=1.3,
                              label=name if number == 0 else None)
        axis.set_title(f"Training episodes against {REDS[red]}", loc="left", fontsize=10,
                       fontweight="bold")
        axis.set_yscale("log")
        axis.set_yticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
        axis.minorticks_off()
        axis.set_xlabel("Training steps in millions")
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Penalty per episode, log scale")
    figure.savefig(path, dpi=200, facecolor="white")


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    # heuristic.csv holds both the models and the scripted defenders
    models = read("results/main.csv") + read("results/heuristic.csv")
    rule = {row["red"]: float(row["mean"]) for row in read("results/baselines.csv") + models
            if row["blue"] == "react_restore"}
    print_table(models, rule)
    draw(models, rule, "docs/results.png")
    draw_curves("docs/curves.png")


if __name__ == "__main__":
    main()
