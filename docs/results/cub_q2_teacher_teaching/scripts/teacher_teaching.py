"""Teacher가 KD에서 전달하는 확률분포를 학습 사진과 처음 보는 사진에서 B0와 비교한다.

입력은 cub_b0_recovered/logits/arrays.csv에 링크된 L4 로짓 배열이며, 한 폴더에 내려받아 경로를 넘긴다.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = 4.0  # 기존 KD 실험의 온도와 같게 둔다.
TEACHERS = ["B0", "B0rec", "B30", "B50", "B70"]
# Student Test 전체 정확도의 seed 3개 평균과 표본 SD이며 기존 결과표에서 옮긴다.
STUDENT_OA = {"B0": (72.22, 0.41), "B0rec": (72.58, 0.22), "B30": (72.43, 0.30),
              "B50": (72.76, 0.20), "B70": (72.89, 0.18)}

parser = argparse.ArgumentParser()
parser.add_argument("logits", type=Path)
parser.add_argument("--out", type=Path, default=HERE.parent / "tables")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def softmax(z, t=1.0):
    z = z / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logits(teacher, split):
    return np.load(args.logits / f"{teacher}_{split}_logits.npy").astype(np.float64)


rows = []
for teacher in TEACHERS:
    row = {"teacher": teacher}
    for split in ("train", "test"):
        y = np.load(args.logits / f"{split}_labels.npy")
        z, zb = logits(teacher, split), logits("B0", split)
        p1, pt = softmax(z), softmax(z, T)
        row[f"{split}_acc"] = (z.argmax(1) == y).mean() * 100
        # 1등 답에 준 확률의 평균으로 Teacher가 얼마나 확신하는지 잰다.
        row[f"{split}_top1_confidence"] = p1.max(1).mean() * 100
        # 온도 T에서 정답이 아닌 클래스에 나눠 준 확률로 전달되는 유사도 정보의 양을 잰다.
        row[f"{split}_nontarget_mass_T4"] = (1 - pt[np.arange(len(y)), y]).mean() * 100
        # 같은 사진에서 B0와 확률분포가 다른 정도를 Total Variation으로 잰다.
        row[f"{split}_tv_vs_B0_T4"] = 0.5 * np.abs(softmax(zb, T) - pt).sum(1).mean() * 100
        row[f"{split}_top1_agree_B0"] = (z.argmax(1) == zb.argmax(1)).mean() * 100
    row["student_test_acc"], row["student_test_acc_sd"] = STUDENT_OA[teacher]
    rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

with open(args.out / "teacher_teaching.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row)
