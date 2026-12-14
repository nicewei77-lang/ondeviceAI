"""pcr_summary.csv로 짝 오답 비율과 Easy, Hard 정확도 그래프를 그린다."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "tables" / "pcr_summary.csv"
FIGURES = HERE.parent / "figures"
TEXT, SUB, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"

plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "Malgun Gothic", "AppleGothic", "sans-serif"],
                     "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bdbdbd", "xtick.color": "#666666", "ytick.color": "#666666"})
rows = {r["model"]: r for r in csv.DictReader(open(TABLE, encoding="utf-8"))}
FIGURES.mkdir(parents=True, exist_ok=True)


def value(model, key):
    return float(rows[model][key])


def style(ax):
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# 닮은 새를 틀렸을 때 B0가 혼동하던 짝으로 답한 비율을 비교한다.
order = [("Student (KD 없음)", "Student\nKD 없음"), ("Student KD B0", "Student\nKD B0"),
         ("Student KD B30", "Student\nKD B30"), ("Student KD B50", "Student\nKD B50"),
         ("Student KD B70", "Student\nKD B70"), ("Teacher B0", "Teacher B0\n(참고)")]
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
for x, (model, _) in enumerate(order):
    color = GRAY if model.startswith("Teacher") else (ORANGE if "없음" in model else BLUE)
    v, sd = value(model, "partner_share"), value(model, "partner_share_sd")
    ax.bar(x, v, width=0.6, color=color, edgecolor="white", linewidth=2)
    if sd:
        ax.errorbar(x, v, yerr=sd, color=TEXT, capsize=4, lw=1.2)
    ax.text(x, v + sd + 1.0, f"{v:.1f}%", ha="center", color=TEXT, fontsize=11)
ax.set_xticks(range(len(order)), [label for _, label in order])
ax.set_ylim(0, 48)
ax.set_ylabel("닮은 새 오답 중 짝으로 간 비율 (%)")
style(ax)
ax.set_title("KD를 받은 Student는 틀릴 때도 Teacher처럼 닮은 짝으로 틀린다", loc="left", color=TEXT, fontsize=14, pad=14)
fig.text(0.01, 0.01, "Hard40의 Test 오답 중 B0가 Validation에서 가장 혼동한 짝 클래스로 답한 비율, Student는 seed 3개 평균과 표본 SD",
         color=SUB, fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIGURES / "partner_share.png")
plt.close(fig)

# 닮은 새 40종과 나머지 160종의 정확도를 나눠 비교한다.
order = [("Teacher B0", "Teacher\nB0"), ("Teacher B70", "Teacher\nB70"), ("Student (KD 없음)", "Student\nKD 없음"),
         ("Student KD B0", "Student\nKD B0"), ("Student KD B70", "Student\nKD B70")]
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
width = 0.36
for x, (model, _) in enumerate(order):
    for dx, key, color in ((-width / 2 - 0.01, "Easy", BLUE), (width / 2 + 0.01, "Hard", ORANGE)):
        v = value(model, key)
        ax.bar(x + dx, v, width=width, color=color, edgecolor="white", linewidth=2)
        ax.text(x + dx, v + 1.2, f"{v:.1f}", ha="center", color=TEXT, fontsize=10)
ax.set_xticks(range(len(order)),
              [f"{label}\n차이 {value(m, 'Easy') - value(m, 'Hard'):.1f}p" for m, label in order])
ax.set_ylim(0, 100)
ax.set_ylabel("Test 정확도 (%)")
style(ax)
ax.legend(handles=[Patch(color=BLUE, label="나머지 160종 (Easy)"), Patch(color=ORANGE, label="닮은 새 40종 (Hard)")],
          frameon=False, loc="upper right", ncol=2)
ax.set_title("닮은 새와 나머지 새의 정확도 차이는 모든 조건에서 23~26p로 비슷하다", loc="left", color=TEXT, fontsize=14, pad=14)
fig.text(0.01, 0.01, "Teacher 가지치기와 KD가 닮은 새만 따로 더 떨어뜨리지 않았다, Student는 seed 3개 평균", color=SUB, fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIGURES / "easy_vs_hard.png")
plt.close(fig)
