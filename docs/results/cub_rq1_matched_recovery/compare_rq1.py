"""CUB RQ1의 Student Test 결과를 동일한 초기화 seed별로 비교한다."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1]
TAYLOR = RESULTS / "cub_taylor_ce_kl_from_b0/student_metrics.csv"
REC80 = RESULTS / "cub_b0_recovered/student/metrics.csv"
SEEDS = (42, 43, 44)
PAIRS = {40: ("KD_B0rec40", "KD_B30"), 60: ("KD_B0rec60", "KD_B50"),
         80: ("KD_B0rec80", "KD_B70")}
METRICS = {"accuracy_pct": "전체", "hard_accuracy_pct": "Hard40"}
T4_NOTE = "T4와 L4 혼합 보조 비교. 40, 60 epoch 차이에 기기 영향 포함 가능."


def student_gpu(condition):
    return "NVIDIA T4" if condition.endswith("_T4") else "NVIDIA L4"


def read_runs(path, conditions, *, legacy=False):
    """하나의 결과표에서 각 조건의 완료된 세 seed를 검증하고 열 이름을 통일한다."""
    if path.is_dir():
        path = path / "results/student_metrics.csv"
    runs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}의 CSV 헤더가 없거나 중복됐다.")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("CSV 열 수 불일치")
                name = row["condition"]
                if path == TAYLOR and name == "Student_only":
                    continue
                seed = int(row["seed"])
                if name not in conditions or seed not in SEEDS:
                    raise ValueError(f"예상하지 않은 조건 또는 seed {name}, {seed}")
                if legacy:
                    name = "KD_B0rec80"
                    if int(row["epochs_completed"]) != 60:
                        raise ValueError("Student 60 epoch 미완료")
                elif int(row["evaluation_batch_size"]) != 16:
                    raise ValueError("평가 배치 불일치")
                if (name, seed) in runs:
                    raise ValueError(f"중복 조건과 seed {name}, {seed}")
                epoch = int(row["selected_epoch" if legacy else "selected_epoch_1based"])
                if not 1 <= epoch <= 60:
                    raise ValueError("선택 epoch 범위 오류")
                total = int(row["test_samples" if legacy else "num_samples"])
                if total != 5794 or int(row["hard_samples"]) != 1164:
                    raise ValueError("Test 또는 Hard40 표본 수 불일치")
                scores = {key: float(row["test_" + key if legacy else key]) for key in METRICS}
                if not all(0 <= score <= 100 for score in scores.values()):
                    raise ValueError("정확도 범위 오류")
                runs[name, seed] = dict(condition=name, seed=seed, selected_epoch=epoch, **scores)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{path} {reader.line_num}행 오류 ({error})") from error
    if len(runs) != len(conditions) * len(SEEDS):
        raise ValueError(f"{path}에 조건별 seed 42, 43, 44가 모두 있어야 한다.")
    return runs


def summarize(runs, metric, lhs, rhs=None):
    """반올림 전 같은 seed의 차이를 먼저 구하고 그 차이의 표본 표준편차를 계산한다."""
    if (lhs, SEEDS[0]) not in runs or (rhs and (rhs, SEEDS[0]) not in runs):
        return {}
    values = [runs[lhs, seed][metric] - (runs[rhs, seed][metric] if rhs else 0)
              for seed in SEEDS]
    return dict(zip(SEEDS, values), mean=mean(values), sample_sd=stdev(values))


def compare(rec40=None, rec60=None, *, t4=False):
    runs = read_runs(TAYLOR, {"KD_B0", "KD_B30", "KD_B50", "KD_B70"})
    runs.update(read_runs(REC80, {"KD_B0rec"}, legacy=True))
    pairs = PAIRS.copy()
    for budget, path in ((40, rec40), (60, rec60)):
        recovered, pruned = PAIRS[budget]
        if t4:
            recovered += "_T4"
            pairs[budget] = (recovered, pruned)
        if path is not None:
            runs.update(read_runs(path, {recovered}))

    accuracy, differences = [], []
    for metric in METRICS:
        for budget, pair in {0: ("KD_B0",), **pairs}.items():
            for name in pair:
                scores = summarize(runs, metric, name)
                accuracy.append((metric, budget, name, scores))
                if budget:
                    ref = "KD_B0" if name == pair[0] else pair[0]
                    differences.append((metric, budget, name, ref, summarize(runs, metric, name, ref)))
    return runs, accuracy, differences


def save_table(path, columns, data, unit, *, t4=False):
    keys = (*SEEDS, "mean", "sample_sd")
    extra = [f"{col}_gpu" for col in columns[2:]] + ["comparison_note"] if t4 else []
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*columns, "status", *(f"seed_{s}_{unit}" for s in SEEDS),
                         f"mean_{unit}", f"sample_sd_{unit}", *extra])
        for *fields, scores in data:
            devices = [student_gpu(name) for name in fields[2:]] + [T4_NOTE] if t4 else []
            writer.writerow([*fields, "측정" if scores else "미측정", *(scores.get(k) for k in keys), *devices])


def draw_svg(path, accuracy, differences, *, t4=False):
    """두 정확도 지표별로 조건 평균과 동일 seed의 변화량을 나란히 표시한다."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 840" role="img">',
           '<title>CUB RQ1 Student 평균 정확도와 seed별 차이</title>',
           '<rect width="1120" height="840" fill="white"/>',
           '<g font-family="Apple SD Gothic Neo, Malgun Gothic, sans-serif" font-size="15">']

    def label(x, y, text, color="#183149", anchor="start", size=15):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                   f'font-size="{size}">{text}</text>')

    def line(x, y, end, color="#dfe6ed", width=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{y}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    label(26, 37, "CUB-200-2011   /   Student Test 정확도와 같은 seed의 차이", size=23)
    if t4:
        label(1093, 37, T4_NOTE, "#963917", anchor="end")
    label(26, 66, "파랑은 채널 유지, 주황은 단계적 프루닝. 차이 막대는 중앙 0에서 왼쪽이 감소, 오른쪽이 증가.", "#53677b")
    deltas = {(m, name): (ref, scores) for m, _, name, ref, scores in differences}
    limit = max(abs(v) for *_, scores in differences for k, v in scores.items() if k in SEEDS) or 1
    for i, (metric, title) in enumerate(METRICS.items()):
        top = 108 + i * 365
        data = [(b, name, scores) for m, b, name, scores in accuracy if m == metric]
        values = [scores["mean"] for _, _, scores in data if scores]
        lo, hi = min(values), max(values)
        label(26, top, f"{title} 정확도 (%)", size=19)
        label(557, top, "정확도 차이 (%p)", size=19)
        label(26, top + 29, "epoch")
        label(102, top + 29, "Teacher")
        label(234, top + 29, "평균", anchor="middle")
        label(304, top + 29, f"{lo:.2f}", anchor="middle")
        label(501, top + 29, f"{hi:.2f}", anchor="middle")
        label(557, top + 29, "비교 방향")
        for j, key in enumerate((*SEEDS, "mean")):
            label(771 + j * 96, top + 29, "평균" if key == "mean" else f"seed {key}", anchor="middle")
        for n, (budget, name, scores) in enumerate(data):
            y = top + 60 + 41 * n
            pruned = name in ("KD_B30", "KD_B50", "KD_B70")
            color = "#ae4619" if pruned else "#145ba0"
            short = name.removeprefix("KD_")
            if not pruned:
                line(26, y - 21, 1093)
                label(26, y + 4, budget)
            label(102, y + 4, f"{short} ({short[1:]}%)" if pruned else short, color)
            line(304, y, 501, width=2)
            if scores:
                value = scores["mean"]
                label(234, y + 4, f"{value:.4f}", anchor="middle")
                x = 304 + 197 * (value - lo) / (hi - lo or 1)
                svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')
            else:
                label(234, y + 4, "미측정", anchor="middle")
            if not budget:
                label(557, y + 4, "B0 기준", "#53677b")
                continue
            ref, delta = deltas[metric, name]
            label(557, y + 4, f'{short} − {ref.removeprefix("KD_")}', color)
            if not delta:
                label(771, y + 4, "미측정", anchor="middle")
                continue
            for j, key in enumerate((*SEEDS, "mean")):
                x, value = 771 + j * 96, delta[key]
                label(x, y, f"{value:+.4f}", anchor="middle")
                line(x - 39, y + 10, x + 39, width=4)
                line(x, y + 10, x + 39 * value / limit, color, 5)
    svg.append("</g></svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for budget in (40, 60):
        parser.add_argument(f"--rec{budget}", type=Path, help=f"B0rec{budget} KD_OUTPUT 폴더 또는 Student CSV")
    parser.add_argument("--t4", action="store_true", help="신규 B0rec40, B0rec60은 T4, 기존 결과는 L4로 비교한다.")
    parser.add_argument("--out", type=Path, help="CSV와 SVG를 저장할 폴더. 생략하면 콘솔에서만 검산한다.")
    args = parser.parse_args(argv)
    try:
        runs, accuracy, differences = compare(args.rec40, args.rec60, t4=args.t4)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
                fields = ["condition", "seed", "selected_epoch", *METRICS]
                if args.t4:
                    fields.extend(["condition_gpu", "comparison_note"])
                    for (name, _), row in runs.items():
                        row.update(condition_gpu=student_gpu(name), comparison_note=T4_NOTE)
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(runs[k] for k in sorted(runs))
            save_table(args.out / "accuracy.csv", ["metric", "budget", "condition"], accuracy, "pct", t4=args.t4)
            save_table(args.out / "differences.csv", ["metric", "budget", "lhs", "rhs"], differences, "pp", t4=args.t4)
            draw_svg(args.out / "comparison.svg", accuracy, differences, t4=args.t4)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    if args.t4:
        print(T4_NOTE)
    print(f"Student {len(runs) // 3}/7조건, {len(runs)}/21행 검산. 같은 seed별 차이의 평균 ± 표본 SD")
    for metric, budget, lhs, rhs, scores in differences:
        result = f"{scores['mean']:+.4f} ± {scores['sample_sd']:.4f}%p" if scores else "미측정"
        print(f"{METRICS[metric]:6} {budget} epoch   {lhs} − {rhs}   {result}")


if __name__ == "__main__":
    main()
