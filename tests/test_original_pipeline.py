import copy
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from firm_blackbox_llm.controller_inputs import VARIANTS
from firm_blackbox_llm.firm_core import FIRMConfig
from firm_blackbox_llm.scripts import build_rq1_prompts as pipeline
from firm_blackbox_llm.scripts import profile_runtime_breakdown as runtime_profile
from firm_blackbox_llm.scripts import summarize_rq3_validation as validation_summary


ROOT = Path(__file__).resolve().parents[1]


class OriginalPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.dataset = self.directory / "interactions.csv"
        with self.dataset.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["user_idx", "item_idx", "timestamp"])
            for user in range(2):
                for index in range(60):
                    writer.writerow([user, user * 30 + index % 30, index])
        self.config = json.loads(json.dumps(asdict(FIRMConfig(
            policies=(0.0, 0.2), lambda_h=0.5, theta=0.5, alpha=0.5,
            gamma_r=0.7, gamma_v=1.0, m_v=1, xi=0.5, eta_max=1.0))))
        self.config_path = self.write("config.json", self.config)
        self.embeddings_path = self.write("embeddings.json", {
            "curvature": 1.0, "sigma": 0.5,
            "embeddings": {str(item): [0.01 + item * 0.001, 0.02] for item in range(60)},
            "provenance": {"split": "initialization", "dataset": "toy", "seed": 17,
                           "description": "Synthetic fixed coordinates for deterministic integration tests only."}})
        self.utility_paths = {}
        for variant in set(VARIANTS.values()):
            self.utility_paths[variant] = self.write(f"utility-{variant}.json", {
                "utilities": {"0.0": 0.1, "0.2": 0.9},
                "provenance": {"split": "validation", "dataset": "toy", "seed": 17,
                               "description": "Synthetic utility constants for deterministic tests only."},
                "calibration": {"controller_config": self.config, "variant": variant,
                                "embeddings_sha256": hashlib.sha256(self.embeddings_path.read_bytes()).hexdigest()}})
        self.manifest = self.write("controller-inputs.json", {
            method: {"embeddings": self.embeddings_path.name, "controller_config": self.config_path.name,
                     "policy_utilities": self.utility_paths[variant].name}
            for method, variant in VARIANTS.items()})

    def write(self, name, value):
        path = self.directory / name
        path.write_text(json.dumps(value, indent=2) + "\n")
        return path

    def arguments(self, methods=("care",), conditions=("clean",)):
        return ["--dataset-name", "toy", "--dataset-path", str(self.dataset),
                "--output", str(self.directory / "prompts.jsonl"), "--seed", "17",
                "--max-users", "2", "--max-rounds-per-user", "3", "--negatives", "9",
                "--random-noise-prob", "1.0", "--embeddings", str(self.embeddings_path),
                "--controller-config", str(self.config_path), "--policy-utilities", str(self.utility_paths["full"]),
                "--methods", *methods, "--conditions", *conditions]

    def args(self, methods=("care",), conditions=("clean",)):
        return pipeline.parse_args(self.arguments(methods, conditions))

    def test_one_global_monitor_initialization_and_validation_warmup(self):
        records, audits, ledger, totals = pipeline.build_experiment(self.args())
        validation = [audit for audit in audits if audit["phase"] == "validation"]
        self.assertEqual(len(validation), 6)
        self.assertEqual(len(audits), 9)
        self.assertEqual(len(records), 6)
        for audit in audits:
            self.assertEqual({event["user_id"] for event in audit["events"]}, {"0", "1"})
        self.assertEqual(validation[1]["policies"]["0.0"]["validated_admitted_mass"], 2.0)
        self.assertAlmostEqual(validation[2]["policies"]["0.0"]["log_e"], math.log(1.5))
        self.assertAlmostEqual(validation[-1]["policies"]["0.0"]["log_e"], 4 * math.log(1.5))
        self.assertTrue(validation[-1]["committed"])
        for record in records:
            if record["round_idx"] == 0:
                ids = [event["event_id"] for event in record["context"]]
                self.assertEqual(sum(":init:" in event_id for event_id in ids), 30)
                self.assertIn(f"clean:{record['user_idx']}:validation:5", ids)
        total = next(iter(totals.values()))
        self.assertEqual(total["events"], 6)
        self.assertEqual(total["test_rounds"], 3)
        self.assertEqual(len([row for row in ledger if row["phase"] == "validation"]), 12)

    def test_care_only_never_calls_support_heuristic_and_context_is_pre_feedback(self):
        with mock.patch.object(pipeline, "support_score", side_effect=AssertionError("unexpected support heuristic")):
            records, audits, _, _ = pipeline.build_experiment(self.args())
        by_round = {audit["round_idx"]: audit for audit in audits if audit["phase"] == "test"}
        for record in records:
            current = by_round[record["round_idx"]]
            current_ids = {event["event_id"] for event in current["events"]}
            self.assertFalse(current_ids.intersection(event["event_id"] for event in record["context"]))
            self.assertTrue(all(event["round"] < current["round"] for event in record["context"]))
            self.assertEqual([event["round"] for event in record["context"]], sorted(event["round"] for event in record["context"]))
            self.assertTrue(all("source" not in event for event in record["context"]))

    def test_candidate_and_committed_weights_are_fixed_at_arrival(self):
        _, audits, _, _ = pipeline.build_experiment(self.args(conditions=("random",)))
        arrivals = {event["event_id"]: event for audit in audits for event in audit["events"]}
        validated = [event for audit in audits for event in audit["validated_events"]]
        self.assertGreater(len(validated), 0)
        for event in validated:
            original = arrivals[event["event_id"]]
            self.assertEqual(event["candidate_weights"], original["candidate_weights"])
            self.assertEqual(event["committed_weight"], original["committed_weight"])
        self.assertEqual(len({event["event_id"] for event in validated}), len(validated))

    def test_changing_only_noise_source_tags_cannot_change_prompts_or_controller(self):
        args = self.args(conditions=("random",))
        original_noise = pipeline.maybe_insert_random_noise
        first_records, first_audits, first_ledger, first_totals = pipeline.build_experiment(args)
        def relabel_noise(**kwargs):
            before = len(kwargs["history"])
            original_noise(**kwargs)
            for row in kwargs["history"][before:]:
                row["source"] = "observed"
        with mock.patch.object(pipeline, "maybe_insert_random_noise", side_effect=relabel_noise):
            second_records, second_audits, second_ledger, second_totals = pipeline.build_experiment(args)
        self.assertEqual(first_audits, second_audits)
        for first, second in zip(first_records, second_records):
            for key in ("prompt", "prompt_id", "context", "candidates", "method_payload"):
                self.assertEqual(first[key], second[key])
        self.assertEqual([row["weight"] for row in first_ledger], [row["weight"] for row in second_ledger])
        self.assertTrue(any(row["inserted_unreliable"] for row in first_ledger))
        self.assertFalse(any(row["inserted_unreliable"] for row in second_ledger))
        self.assertGreater(next(iter(first_totals.values()))["d_gt"], 0)
        self.assertEqual(next(iter(second_totals.values()))["d_gt"], 0.0)

    def test_comparison_methods_are_retained_and_use_identical_candidate_lists(self):
        methods = ("llmrank_full", "llmrank_recent", "llmrank_decay", "more", "ltt_static", "map", "pure", "care")
        records, _, ledger, totals = pipeline.build_experiment(self.args(methods=methods))
        self.assertEqual({record["method"] for record in records}, set(methods))
        grouped = {}
        for record in records:
            grouped.setdefault((record["condition"], record["user_idx"], record["round_idx"]), []).append(record)
        for rows in grouped.values():
            self.assertEqual(len(rows), len(methods))
            self.assertTrue(all(row["candidates"] == rows[0]["candidates"] for row in rows))
            self.assertTrue(all(row["true_key"] == rows[0]["true_key"] for row in rows))
        self.assertEqual({row["method"] for row in ledger}, set(methods))
        self.assertEqual(len(totals), len(methods))

    def test_each_condition_has_a_fresh_controller(self):
        _, audits, _, totals = pipeline.build_experiment(self.args(conditions=("clean", "random")))
        starts = [audit for audit in audits if audit["phase"] == "validation" and audit["round_idx"] == 0]
        self.assertEqual({audit["condition"] for audit in starts}, {"clean", "random"})
        for audit in starts:
            self.assertFalse(audit["committed"])
            self.assertEqual(audit["validated_events"], [])
            self.assertEqual(audit["policies"]["0.0"]["log_e"], 0.0)
            self.assertEqual(audit["policies"]["0.0"]["prior_validation_rounds"], 0)
        self.assertEqual(len(totals), 2)

    def test_all_ablation_variants_require_matching_utility_binding(self):
        methods = pipeline.CARE_METHODS
        args = self.args(methods=methods)
        args.controller_inputs = str(self.manifest)
        with mock.patch.object(pipeline, "support_score", side_effect=AssertionError("unexpected support heuristic")):
            records, audits, _, _ = pipeline.build_experiment(args)
        self.assertEqual({record["method"] for record in records}, set(methods))
        for audit in audits:
            self.assertEqual(audit["variant"], VARIANTS[audit["method"]])
        wrong = self.args(methods=("care_euclidean",))
        with self.assertRaisesRegex(ValueError, "variant cosine"):
            pipeline.build_experiment(wrong)
        missing = self.args()
        missing.controller_config = None
        with self.assertRaisesRegex(ValueError, "controller_config"):
            pipeline.build_experiment(missing)
        incomplete = copy.deepcopy(self.config)
        del incomplete["gamma_v"]
        utilities = json.loads(self.utility_paths["full"].read_text())
        utilities["calibration"]["controller_config"] = incomplete
        wrong = self.args()
        wrong.policy_utilities = str(self.write("incomplete-calibration.json", utilities))
        with self.assertRaisesRegex(ValueError, "effective controller configuration"):
            pipeline.build_experiment(wrong)

    def test_manifest_omissions_keep_direct_cli_paths_relative_to_current_directory(self):
        nested = self.directory / "nested"
        nested.mkdir()
        manifest = nested / "inputs.json"
        manifest.write_text(json.dumps({"care": {}}))
        args = self.args()
        args.controller_inputs = str(manifest)
        args.embeddings = os.path.relpath(self.embeddings_path, Path.cwd())
        args.controller_config = os.path.relpath(self.config_path, Path.cwd())
        args.policy_utilities = os.path.relpath(self.utility_paths["full"], Path.cwd())
        records, audits, _, totals = pipeline.build_experiment(args)
        self.assertEqual(len(records), 6)
        self.assertEqual(len(audits), 9)
        self.assertEqual(len(totals), 1)

    def test_metadata_byte_changes_invalidate_run_ids_even_when_prompts_are_identical(self):
        metadata = self.write("metadata.json", {"unused-key": {"description": "first"}})
        args = self.args()
        args.item_metadata = str(metadata)
        first, _, _, _ = pipeline.build_experiment(args)
        metadata.write_text(json.dumps({"unused-key": {"description": "second"}}))
        second, _, _, _ = pipeline.build_experiment(args)
        self.assertEqual([row["prompt"] for row in first], [row["prompt"] for row in second])
        self.assertEqual([row["context"] for row in first], [row["context"] for row in second])
        self.assertNotEqual({row["run_id"] for row in first}, {row["run_id"] for row in second})
        self.assertTrue(all(before["prompt_id"] != after["prompt_id"] for before, after in zip(first, second)))

    def test_streaming_sinks_and_cli_sidecars_match_in_memory_totals(self):
        args = self.args(conditions=("clean", "random"))
        records, audits, ledger, totals = pipeline.build_experiment(args)
        streamed_records, streamed_audits, streamed_ledger = [], [], []
        collected = pipeline.build_experiment(args, record_sink=streamed_records.append,
                                              audit_sink=streamed_audits.append, ledger_sink=streamed_ledger.append)
        self.assertEqual(collected[:3], ([], [], []))
        self.assertEqual(collected[3], totals)
        self.assertEqual(streamed_audits, audits)
        self.assertEqual(streamed_ledger, ledger)
        for row in streamed_records:
            row["admission_totals"] = totals[row["run_id"]]
        self.assertEqual(streamed_records, records)
        result = subprocess.run([sys.executable, str(ROOT / "firm_blackbox_llm/scripts/build_rq1_prompts.py"),
                                 *self.arguments(conditions=("clean", "random"))], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = Path(args.output)
        def lines(path):
            return [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(lines(output), records)
        self.assertEqual(lines(Path(str(output) + ".controller.jsonl")), audits)
        self.assertEqual(lines(Path(str(output) + ".admissions.jsonl")), ledger)
        self.assertEqual(json.loads(Path(str(output) + ".admission_summary.json").read_text()), list(totals.values()))

    def test_rq3_uses_once_only_matured_test_events_and_keeps_unknown_labels_missing(self):
        records, audits, ledger, _ = pipeline.build_experiment(self.args(conditions=("random",)))
        test_audits = [audit for audit in audits if audit["phase"] == "test"]
        result = validation_summary.summarize_group(test_audits, ledger, len(records), 0.5)
        self.assertEqual(result["validated_events"], 8)
        self.assertEqual(result["reliable_validated_events"], 4)
        self.assertEqual(result["unreliable_validated_events"], 4)
        self.assertEqual(result["event_admission_risk"], 0.5)
        changed = copy.deepcopy(ledger)
        first_test = next(row for row in changed if row["phase"] == "test")
        first_test["inserted_unreliable"] = None
        unknown = validation_summary.summarize_group(test_audits, changed, len(records), 0.5)
        self.assertEqual(unknown["unknown_label_events"], 1)
        self.assertIsNone(unknown["event_admission_risk"])
        self.assertIsNone(unknown["validation_accuracy"])
        self.assertIsNone(unknown["support_auc_reliable_gt_unreliable"])
        prompts = self.directory / "rq3-prompts.jsonl"
        for path, rows in ((prompts, records), (Path(str(prompts) + ".controller.jsonl"), audits),
                           (Path(str(prompts) + ".admissions.jsonl"), ledger)):
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        output = self.directory / "rq3.json"
        command = [sys.executable, str(ROOT / "firm_blackbox_llm/scripts/summarize_rq3_validation.py"),
                   "--prompts", str(prompts), "--risk-tolerance", "0.5", "--output-json", str(output),
                   "--output-csv", str(self.directory / "rq3.csv")]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        saved = next(row for row in json.loads(output.read_text()) if row["condition"] == "random" and row["phase"] == "test")
        for key, value in result.items():
            self.assertEqual(saved[key], value)

    def test_runtime_profiler_measures_shared_test_rounds_and_leaves_llm_time_unknown(self):
        records, audits, _, _ = pipeline.build_experiment(self.args(conditions=("random",)), profile=True)
        totals, batches = runtime_profile.profile_totals(audits)
        self.assertEqual(batches, 3)
        self.assertEqual(len(records), 6)
        expected_seconds = sum(audit["timings_ms"]["total"] for audit in audits if audit["phase"] == "test") / 1000
        self.assertAlmostEqual(sum(totals.values()), expected_seconds)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            runtime_profile.profile_totals(audits + [next(audit for audit in audits if audit["phase"] == "test")])
        output = self.directory / "timings.csv"
        command = [sys.executable, str(ROOT / "firm_blackbox_llm/scripts/profile_runtime_breakdown.py"),
                   "--dataset-name", "toy", "--dataset-path", str(self.dataset), "--seed", "17",
                   "--max-users", "2", "--max-rounds-per-user", "3", "--negatives", "9",
                   "--embeddings", str(self.embeddings_path), "--controller-config", str(self.config_path),
                   "--policy-utilities", str(self.utility_paths["full"]), "--conditions", "random",
                   "--output-csv", str(output), "--output-latex", str(self.directory / "timings.tex")]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        with output.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(all(row["batches"] == "3" for row in rows))
        for row in rows:
            if row["component"] in {"LLM generation", "Total"}:
                self.assertEqual(row["time_per_batch_seconds"], "")
            else:
                self.assertGreaterEqual(float(row["time_per_batch_seconds"]), 0)
            self.assertEqual(row["share"], "")


if __name__ == "__main__":
    unittest.main()
