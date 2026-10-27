import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from firm_blackbox_llm.scripts.summarize_shift_recovery import load_rows, summarize_rows


def trajectory(values, references=None, *, seed=17, condition="transient"):
    if references is None:
        references = [1.0] * len(values)
    return [
        {"seed": seed, "method": "firm", "condition": condition,
         "relative_round": round_number, "ndcg": value, "reference_ndcg": reference}
        for round_number, (value, reference) in enumerate(zip(values, references), 1)
    ]


class ShiftMetricTests(unittest.TestCase):
    def test_one_hit_is_insufficient_and_censored_delay_is_not_zero(self):
        runs, summary = summarize_rows(trajectory([0.2, 1.0, 0.2, 0.2]))
        self.assertEqual(runs[0]["status"], "censored")
        self.assertEqual(runs[0]["observed_rounds"], 4)
        self.assertIsNone(runs[0]["reported_delay"])
        self.assertIsNone(runs[0]["streak_start_round"])
        self.assertIsNone(summary["groups"][0]["mean_reported_delay_among_reached"])
        self.assertEqual(summary["groups"][0]["reached_fraction"], 0)

    def test_break_resets_streak_and_records_both_rounds(self):
        runs, _ = summarize_rows(trajectory([1.0, 1.0, 0.94, 0.95, 0.95, 0.95, 1.0]))
        self.assertEqual(runs[0]["streak_start_round"], 4)
        self.assertEqual(runs[0]["confirmation_round"], 6)
        self.assertEqual(runs[0]["reported_delay"], 6)
        alternate, _ = summarize_rows(trajectory([1, 1, 0.94, 1, 1, 1]), "streak-start")
        self.assertEqual(alternate[0]["reported_delay"], 4)
        self.assertEqual(alternate[0]["confirmation_round"], 6)

    def test_changing_reference_is_compared_round_by_round(self):

        runs, _ = summarize_rows(trajectory([0.95, 0.475, 0.76], [1, 0.5, 0.8]))
        self.assertEqual(runs[0]["confirmation_round"], 3)

        runs, _ = summarize_rows(trajectory([0.6, 0.7, 0.8, 0.85], [0.5, 0.6, 1, 1]))
        self.assertEqual(runs[0]["status"], "censored")

    def test_superior_performance_qualifies_and_condition_thresholds_differ(self):
        values = [0.9, 0.91, 1.0]
        transient, _ = summarize_rows(trajectory(values))
        sustained, _ = summarize_rows(trajectory(values, condition="sustained_shift"))
        self.assertEqual(transient[0]["status"], "censored")
        self.assertEqual(sustained[0]["confirmation_round"], 3)
        superior, _ = summarize_rows(trajectory([1.0, 1.0, 1.0], [0.5, 0.5, 0.5]))
        self.assertEqual(superior[0]["confirmation_round"], 3)

    def test_short_horizon_is_censored_and_mean_conditions_on_reached(self):
        rows = trajectory([1, 1, 1], seed=1) + trajectory([0, 0], seed=2)
        runs, summary = summarize_rows(rows)
        group = summary["groups"][0]
        self.assertEqual(group["reached_fraction"], 0.5)
        self.assertEqual(group["censored_runs"], 1)
        self.assertEqual(group["mean_reported_delay_among_reached"], 3)
        self.assertEqual(group["postshift_mean_ndcg"], 0.5)
        self.assertEqual(runs[1]["status"], "censored")

    def test_gaps_duplicates_and_missing_round_one_raise(self):
        for rounds in ([1, 3, 4], [1, 2, 2], [2, 3, 4]):
            rows = trajectory([1, 1, 1])
            for row, relative_round in zip(rows, rounds):
                row["relative_round"] = relative_round
            with self.subTest(rounds=rounds), self.assertRaisesRegex(ValueError, "consecutive"):
                summarize_rows(rows)
        runs, _ = summarize_rows(list(reversed(trajectory([1, 1, 1]))))
        self.assertEqual(runs[0]["confirmation_round"], 3)

    def test_missing_unknown_or_invalid_references_raise(self):
        for reference in (None, "", "unknown", float("nan"), float("inf"), -0.1):
            rows = trajectory([1, 1, 1])
            rows[1]["reference_ndcg"] = reference
            with self.subTest(reference=reference), self.assertRaisesRegex(ValueError, "reference_ndcg"):
                summarize_rows(rows)
        rows = trajectory([1])
        del rows[0]["reference_ndcg"]
        with self.assertRaisesRegex(ValueError, "reference_ndcg"):
            summarize_rows(rows)
        with self.assertRaisesRegex(ValueError, "unknown condition"):
            summarize_rows(trajectory([1, 1, 1], condition="other"))

    def test_invalid_values_and_rounds_raise(self):
        for value in (float("nan"), float("inf"), -1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ndcg"):
                summarize_rows(trajectory([value]))
        for relative_round in (0, -1, "1.0", True):
            rows = trajectory([1])
            rows[0]["relative_round"] = relative_round
            with self.subTest(relative_round=relative_round), self.assertRaisesRegex(ValueError, "positive integer"):
                summarize_rows(rows)
        with self.assertRaisesRegex(ValueError, "no trajectory"):
            summarize_rows([])

    def test_cli_writes_blank_censored_delay_and_null_summary_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, output, summary = [folder / name for name in ("input.csv", "runs.csv", "summary.json")]
            rows = trajectory([0.1, 0.2, 0.3])
            with source.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            script = Path(__file__).resolve().parents[1] / "firm_blackbox_llm/scripts/summarize_shift_recovery.py"
            result = subprocess.run([sys.executable, str(script), "--input", str(source),
                                     "--output-csv", str(output), "--output-json", str(summary)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with output.open() as handle:
                written = list(csv.DictReader(handle))
            self.assertEqual(written[0]["reported_delay"], "")
            self.assertEqual(written[0]["status"], "censored")
            document = json.loads(summary.read_text())
            self.assertIsNone(document["groups"][0]["mean_reported_delay_among_reached"])
            self.assertEqual(document["reported_delay_convention"], "confirmation")

    def test_missing_csv_reference_column_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.csv"
            source.write_text("seed,method,condition,relative_round,ndcg\n1,firm,transient,1,1\n")
            with self.assertRaisesRegex(ValueError, "reference_ndcg"):
                load_rows(source)


if __name__ == "__main__":
    unittest.main()
