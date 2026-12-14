"""실험 원본과 임시 CSV로 RQ1 집계, 입력 검사, 미측정 표시를 검증한다."""

import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

if __package__:
    from . import compare_rq1 as rq
else:
    import compare_rq1 as rq


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "out"

    def fixture(self, budget, original, *, change=None, missing=False, duplicate=False, t4=False):
        """검사용으로 기존 조건의 세 행을 역순으로 복사해 seed 대응과 차이의 부호를 검사한다."""
        suffix = "_T4" if t4 else ""
        rows = [dict(r, condition=f"KD_B0rec{budget}{suffix}") for r in read_csv(rq.TAYLOR)
                if r["condition"] == original]
        if change:
            rows[0].update(change)
        if missing:
            rows.pop()
        if duplicate:
            rows.append(rows[0])
        path = self.root / f"{budget}{suffix}" / "results/student_metrics.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(reversed(rows))
        return path

    def export(self, *args):
        with redirect_stdout(StringIO()) as output:
            rq.main([*args, "--out", str(self.out)])
        ElementTree.parse(self.out / "comparison.svg")
        return output.getvalue()

    def test_existing_results_and_missing(self):
        self.assertIn("15/21", self.export())
        self.assertEqual(len(read_csv(self.out / "runs.csv")), 15)
        rows = read_csv(self.out / "differences.csv")
        self.assertEqual(len(rows), 12)
        means = {(r["metric"], r["lhs"]): round(float(r["mean_pp"]), 4)
                 for r in rows if r["budget"] == "80"}
        self.assertEqual(means, {
            ("accuracy_pct", "KD_B0rec80"): 0.3624, ("accuracy_pct", "KD_B70"): 0.3049,
            ("hard_accuracy_pct", "KD_B0rec80"): 1.0023, ("hard_accuracy_pct", "KD_B70"): -0.2577,
        })
        for row in rows:
            if row["budget"] != "80":
                self.assertEqual(row["status"], "미측정")
                self.assertEqual(row["mean_pp"], "")
        b70 = next(r for r in rows if r["metric"] == "accuracy_pct" and r["lhs"] == "KD_B70")
        self.assertAlmostEqual(float(b70["sample_sd_pp"]), 0.2544, places=4)
        self.assertAlmostEqual(float(b70["seed_42_pp"]), 100 / 5794)

    def test_both_schemas_and_paired_seeds(self):
        a = self.fixture(40, "KD_B0")
        b = self.fixture(60, "KD_B50")
        self.assertEqual(len(rq.compare(a)[0]), 18)
        self.assertIn("21/21", self.export("--rec40", str(a.parents[1]), "--rec60", str(b)))
        runs = read_csv(self.out / "runs.csv")
        self.assertEqual(len({(r["condition"], r["seed"]) for r in runs}), 21)
        self.assertEqual(len(read_csv(self.out / "accuracy.csv")), 14)
        rows = read_csv(self.out / "differences.csv")
        self.assertTrue(all(r["status"] == "측정" for r in rows))
        for row in rows:
            if row["lhs"] in ("KD_B0rec40", "KD_B50"):
                self.assertEqual(float(row["mean_pp"]), 0)
                self.assertEqual(float(row["sample_sd_pp"]), 0)
        b30 = next(r for r in rows if r["metric"] == "accuracy_pct" and r["lhs"] == "KD_B30")
        self.assertAlmostEqual(float(b30["seed_42_pp"]), -200 / 5794)
        self.assertAlmostEqual(float(b30["seed_43_pp"]), 5500 / 5794)

    def test_invalid_input(self):
        cases = [{"missing": True}, {"duplicate": True}]
        for key, value in [
            ("condition", "KD_B0rec60"), ("seed", 45), ("selected_epoch_1based", 0),
            ("num_samples", 5793), ("hard_samples", 1165), ("evaluation_batch_size", 8),
            ("accuracy_pct", "nan"), ("hard_accuracy_pct", 101),
        ]:
            cases.append({"change": {key: value}})
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                rq.compare(self.fixture(40, "KD_B0", **options))
        with self.assertRaises(FileNotFoundError):
            rq.compare(self.root / "missing.csv")

    def test_t4_requires_explicit_mode_and_matching_inputs(self):
        a = self.fixture(40, "KD_B0", t4=True)
        b = self.fixture(60, "KD_B50")
        with self.assertRaises(ValueError):
            rq.compare(a)
        with self.assertRaises(ValueError):
            rq.compare(a, b, t4=True)
        self.assertEqual(len(rq.compare(a, t4=True)[0]), 18)
        self.assertNotIn(rq.T4_NOTE, self.export("--rec60", str(b)))
        self.assertNotIn("comparison_note", read_csv(self.out / "runs.csv")[0])

    def test_t4_comparison_labels(self):
        a = self.fixture(40, "KD_B0", t4=True)
        b = self.fixture(60, "KD_B50", t4=True)
        log = self.export("--t4", "--rec40", str(a), "--rec60", str(b))
        self.assertIn(rq.T4_NOTE, log)
        self.assertIn(rq.T4_NOTE, (self.out / "comparison.svg").read_text(encoding="utf-8"))
        data = read_csv(self.out / "runs.csv")
        summary = read_csv(self.out / "accuracy.csv")
        deltas = read_csv(self.out / "differences.csv")
        self.assertTrue(all(r["comparison_note"] == rq.T4_NOTE for r in data + summary + deltas))
        self.assertEqual(sum(r["condition_gpu"] == "NVIDIA L4" for r in data), 15)
        self.assertEqual({r["condition"] for r in summary if r["condition_gpu"] == "NVIDIA T4"},
                         {"KD_B0rec40_T4", "KD_B0rec60_T4"})
        for row in deltas:
            self.assertEqual(row["lhs_gpu"] == row["rhs_gpu"], row["budget"] == "80")


if __name__ == "__main__":
    unittest.main()
