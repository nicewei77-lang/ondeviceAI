"""teacher_teaching.csv로 학습 사진과 처음 보는 사진에서 B0와 달라진 정도를 그린다."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "tables" / "teacher_teaching.csv"
OUT = HERE.parent / "figures" / "teacher_train_vs_test.png"
LABELS = {"B0rec": "B0rec\n(안 자르고 추가 학습)", "B30": "B30\n(30% 자름)",
          "B50": "B50\n(50% 자름)", "B70": "B70\n(70% 자름)"}

plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "Malgun Gothic", "AppleGothic", "sans-serif"],
                     "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bdbdbd", "xtick.color": "#666666", "ytick.color": "#666666"})
rows = {r["teacher"]: r for r in csv.DictReader(open(TABLE, encoding="utf-8"))}

fig, ax = plt.subplots(figsize=(10, 5.4), dpi=200)
width, blue, orange = 0.36, "#257de0", "#f47230"
for x, teacher in enumerate(LABELS):
    for dx, split, color in ((-width / 2 - 0.01, "train", blue), (width / 2 + 0.01, "test", orange)):
        value = float(rows[teacher][f"{split}_tv_vs_B0_T4"])
        ax.bar(x + dx, value, width=width, color=color, edgecolor="white", linewidth=2)
        ax.text(x + dx, value + 0.25, f"{value:.1f}%", ha="center", color="#191919", fontsize=11)
ax.set_xticks(range(len(LABELS)), list(LABELS.values()))
ax.set_ylim(0, 13)
ax.set_ylabel("B0와 다르게 준 확률 (%)")
ax.yaxis.grid(True, color="#e6e6e6")
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.legend(handles=[Patch(color=blue, label="학습 사진 4,794장, Student가 KD로 배우는 사진"),
                   Patch(color=orange, label="처음 보는 사진 5,794장, 정확도를 재는 평가용(test)")],
          frameon=False, loc="upper left")
ax.set_title("추가 학습하거나 가지치기한 Teacher는 처음 보는 사진에서만 B0와 달라진다",
             loc="left", fontsize=14, color="#191919", pad=14)
fig.text(0.01, 0.01, "학습에 쓰지 않은 사진으로 다시 평가, KD 온도 T=4에서 B0와 확률분포가 다른 정도(TV), "
         "1등 답 일치율은 학습 사진 99.9%, 처음 보는 사진 95%에서 85%, NVIDIA L4 출력", color="#666666", fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 1))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
