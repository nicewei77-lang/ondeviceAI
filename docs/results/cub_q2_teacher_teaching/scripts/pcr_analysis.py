"""Hard40 짝 혼동률(PCR)과 Easy, Hard 정확도를 Test 예측 CSV로 계산한다.

입력은 cub_taylor_ce_kl_from_b0의 예측 CSV와 B0 Validation 혼동 기록이며 새 추론은 하지 않는다.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "cub_taylor_ce_kl_from_b0"

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=SOURCE)
parser.add_argument("--out", type=Path, default=HERE.parent / "tables")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

record = json.loads((args.source / "evidence" / "teacher_complete.json").read_text(encoding="utf-8"))
hard_set = record["hard_set"]
names = record["B0"]["class_names"]
hard = hard_set["class_ids"]
score = {s["label"]: s for s in hard_set["scores"]}
# 각 Hard 클래스와 B0가 Validation에서 가장 많이 혼동한 클래스를 한 쌍으로 묶는다.
partner = {i: score[i]["most_confused_class_id"] for i in hard}
pairs = sorted({tuple(sorted((i, partner[i]))) for i in hard})


def load(name):
    labels, preds = [], []
    with open(args.source / "predictions" / f"{name}.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels.append(int(row["label"]))
            preds.append(int(row["prediction"]))
    return np.array(labels), np.array(preds)


def metrics(y, p):
    in_hard = np.isin(y, hard)
    pcr = np.array([0.5 * ((p[y == i] == j).mean() + (p[y == j] == i).mean()) for i, j in pairs])
    wrong = np.where(in_hard & (p != y))[0]
    partner_share = np.mean([p[k] == partner[y[k]] for k in wrong])
    values = {
        "OA": (p == y).mean() * 100,
        "Hard": (p[in_hard] == y[in_hard]).mean() * 100,
        "Easy": (p[~in_hard] == y[~in_hard]).mean() * 100,
        "PCR": pcr.mean() * 100,
        "partner_share": partner_share * 100,
    }
    return values, pcr * 100


MODELS = [("Teacher B0", ["teacher_0"]), ("Teacher B30", ["teacher_30"]),
          ("Teacher B50", ["teacher_50"]), ("Teacher B70", ["teacher_70"]),
          ("Student (KD 없음)", [f"student_baseline_{s}" for s in (42, 43, 44)])]
for ratio in ("B0", "30", "50", "70"):
    label = "B0" if ratio == "B0" else f"B{ratio}"
    MODELS.append((f"Student KD {label}", [f"student_{ratio}_{s}" for s in (42, 43, 44)]))

KEYS = ["OA", "Hard", "Easy", "PCR", "partner_share"]
summary, by_pair = [], []
for label, files in MODELS:
    results = [metrics(*load(f)) for f in files]
    row = {"model": label, "seeds": len(files)}
    for k in KEYS:
        v = np.array([r[0][k] for r in results])
        row[k] = round(float(v.mean()), 2)
        row[k + "_sd"] = round(float(v.std(ddof=1)), 2) if len(v) > 1 else 0.0
    summary.append(row)
    by_pair.append((label, np.mean([r[1] for r in results], axis=0)))

with open(args.out / "pcr_summary.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
with open(args.out / "pcr_by_pair.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["class_i", "class_j"] + [label for label, _ in by_pair])
    for k, (i, j) in enumerate(pairs):
        writer.writerow([names[i], names[j]] + [round(float(v[k]), 1) for _, v in by_pair])

print(f"pairs={len(pairs)}, hard classes={len(hard)}")
for row in summary:
    print(row)
