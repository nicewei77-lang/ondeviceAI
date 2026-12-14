"""검증된 Test 표로 Teacher, Student, 같은 seed의 차이를 그린다."""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[2] / "docs/results/cub_q3_tiny_vs_b70"
OUT = ROOT / "figures"
NAVY, NOTE = "#162f4a", "#455c73"
BLUE, ORANGE = "#005a9c", "#b54b09"
GREEN, NEG = "#007467", "#af3f26"
PAIRS = ["historical", "pair_1", "pair_2"]
LABELS = ["Historical", "New pair 1", "New pair 2"]
METRICS = [("overall", "Overall   /   5,794 images"), ("hard40", "Hard40   /   1,164 images")]


def data(file):
    with (ROOT / "test" / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def backdrop(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.8, color="#d9e2eb")
    ax.tick_params(length=0, labelcolor=NOTE, pad=7)
    ax.axhline(1.5, ls="--", lw=.9, color="#abbccd")
    ax.set_yticks([2, 1, 0], LABELS)
    ax.set_ylim(-.52, 2.52)


def accuracy():
    values = {(r["pair"], r["teacher"]): r for r in data("summary.csv")}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.1))
    fig.subplots_adjust(left=.126, right=.968, top=.815, bottom=.133, hspace=.52, wspace=.40)
    fig.text(.04, .941, "CUB-200-2011    /    Test top-1 accuracy", size=19, color=NAVY, weight="bold")
    fig.text(.04, .893, "Each student point is a mean over seeds 42, 43 and 44. Whiskers show one sample SD.",
             size=11, color=NOTE)
    for col, (metric, title) in enumerate(METRICS):
        for i, group in enumerate(["Teacher", "Student"]):
            ax = axes[i, col]
            backdrop(ax)
            ax.set_title(f"{group}    /    {title}", color=NAVY, weight="bold", size=11, loc="left", pad=11)
            ax.set_xlim([[(76.9, 82.65), (56, 64)], [(72, 75.85), (49.3, 56.65)]][i][col])
            ax.xaxis.set_major_locator(MultipleLocator([1, 2][col]))
            ax.set_xlabel("Accuracy (%)", color=NOTE, labelpad=5)
            for j, pair in enumerate(PAIRS):
                for name, color, mark, off in [("tiny", BLUE, "o", .185), ("b70", ORANGE, "s", -.185)]:
                    r = values[pair, name]
                    mean = float(r[metric + ("_student_mean_pct" if i else "_teacher_pct")])
                    sd = float(r[metric + "_student_sd_pct"]) if i else None
                    y = 2 - j + off
                    ax.errorbar(mean, y, xerr=sd, fmt=mark, ms=6.5, capsize=3, color=color, lw=1.6)
                    ax.annotate(f"{mean:.2f}", (mean + (sd or 0), y), xytext=(8, 0), va="center",
                                textcoords="offset points", color=color, weight="bold", size=9.5)
    fig.legend([Line2D([], [], linestyle="", marker=m, color=c, ms=8)
                for m, c in [("o", BLUE), ("s", ORANGE)]],
               ["Native Tiny", "Taylor-pruned Base (B70)"], ncol=2, loc="lower center",
               bbox_to_anchor=(.5, .043), frameon=False)
    fig.text(.5, .021, "Historical results are shown separately. Axis ranges differ by panel.",
             ha="center", color=NOTE, size=10)
    fig.savefig(OUT / "test_accuracy.png", dpi=150)
    plt.close(fig)


def differences():
    diffs = {(r["pair"], r["evaluated"]): r for r in data("paired_differences.csv")}
    means = {r["pair"]: r for r in data("student_differences.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.65))
    fig.subplots_adjust(left=.124, right=.968, top=.735, bottom=.253, wspace=.38)
    fig.text(.04, .918, "Student accuracy difference    /    Tiny minus B70", color=NAVY, size=18, weight="bold")
    fig.text(.04, .843, "The overall advantage repeats. Hard40 changes direction between the two new pairs.",
             color=NOTE, size=11.5)
    for ax, (key, title) in zip(axes, METRICS):
        backdrop(ax)
        ax.set_xlim(-1.65, 3.6)
        ax.axvline(0, color=NAVY, lw=1.1)
        ax.set_title(title, loc="left", size=12, weight="bold", color=NAVY, pad=10)
        ax.set_xlabel("Difference (percentage points)", color=NOTE, labelpad=6)
        for i, pair in enumerate(PAIRS):
            col = key + "_pp"
            mean = float(means[pair][col])
            y = 2 - i
            color = GREEN if mean >= 0 else NEG
            ax.plot([0, mean], [y + .14] * 2, color=color, lw=2.8)
            ax.plot(mean, y + .14, "D", ms=7, color=color)
            ax.annotate(f"{mean:+.2f}", (mean, y + .14), xytext=(9, 0) if mean >= 0 else (-9, 0),
                        textcoords="offset points", va="center", ha="left" if mean >= 0 else "right",
                        color=color, weight="bold", size=10.5)
            for j, marker in enumerate(("o", "s", "^")):
                score = float(diffs[pair, f"seed_{42+j}"][col])
                ax.plot(score, y - .19 + (1-j) * .065, marker=marker, ms=6,
                        markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.3)
        ax.text(.5, -.31, f"New pairs only    {float(means['new_pairs_mean'][col]):+.2f} pp",
                transform=ax.transAxes, size=12, color=NAVY, weight="bold", ha="center")
    fig.legend([Line2D([], [], marker=m, color=GREEN if m == "D" else BLUE,
                       markerfacecolor=GREEN if m == "D" else "white", linestyle="", ms=7)
                for m in ("D", "o", "s", "^")], ["Pair mean", "Seed 42", "Seed 43", "Seed 44"],
               ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, .008))
    fig.savefig(OUT / "student_differences.png", dpi=150)
    plt.close(fig)


def seed_scores():
    values = {(r["pair"], r["teacher"], r["evaluated"]): r for r in data("accuracy.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.158, right=.975, top=.78, bottom=.2, wspace=.25)
    fig.text(.05, .914, "MobileNetV3-Large    /    Test accuracy by seed", size=18, color=NAVY, weight="bold")
    fig.text(.05, .848, "Each line connects two students trained from the same initialization.",
             color=NOTE, size=11)
    for ax, (key, title) in zip(axes, METRICS):
        ax.set_title(title, loc="left", size=12, weight="bold", color=NAVY, pad=11)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.8, color="#d9e2eb")
        ax.tick_params(length=0, labelcolor=NOTE, pad=7)
        ax.set_xlim((71.6, 75.4) if key == "overall" else (49.6, 56.5))
        ax.xaxis.set_major_locator(MultipleLocator(1 if key == "overall" else 2))
        ax.set_xlabel("Top-1 accuracy (%)", color=NOTE, labelpad=6)
        ticks, labels = [], []
        for i, pair in enumerate(PAIRS):
            for j, seed in enumerate((42, 43, 44)):
                y = 10 - i * 4 - j
                ticks.append(y)
                labels.append(f"{LABELS[i]}    {seed}" if j == 0 else str(seed))
                tiny, b70 = (float(values[pair, m, f"seed_{seed}"][key + "_pct"]) for m in ("tiny", "b70"))
                ax.plot([b70, tiny], [y, y], color="#97a8b8", lw=1.6)
                for val, col, mark, left in [(b70, ORANGE, "s", b70 <= tiny), (tiny, BLUE, "o", tiny < b70)]:
                    ax.plot(val, y, marker=mark, ms=7 if mark == "o" else 9, color=col, mec="white")
                    ax.annotate(f"{val:.2f}", (val, y), xytext=(-9 if left else 9, 0),
                                textcoords="offset points", va="center", ha="right" if left else "left",
                                color=col, weight="bold", size=9)
        ax.set_yticks(ticks, labels if ax == axes[0] else [42, 43, 44] * 3)
        ax.axhline(7, color="#a8b6c5", ls="--", lw=.9)
        ax.axhline(3, color="#ccd6e0", lw=.9)
        ax.set_ylim(-.65, 10.65)
    fig.legend([Line2D([], [], linestyle="", marker=m, color=c, ms=8)
                for m, c in [("o", BLUE), ("s", ORANGE)]],
               ["Native Tiny", "Taylor-pruned Base (B70)"], ncol=2, loc="lower center",
               bbox_to_anchor=(.5, .02), frameon=False)
    fig.savefig(OUT / "student_seeds.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    accuracy()
    differences()
    seed_scores()
