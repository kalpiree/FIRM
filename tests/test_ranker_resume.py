import argparse
import json
from pathlib import Path
import tempfile
import unittest

from firm_blackbox_llm.scripts.audit_rq1_run import completion_audit
from firm_blackbox_llm.scripts.run_local_llm_ranker import load_done, ranking_identity, read_prompts, validate_record_contract
from firm_blackbox_llm.scripts.summarize_llm_rankings import aggregate_admission, run_key, summarize_rows
from firm_blackbox_llm.scripts.build_rq1_tables import validate_summary


def current_record(prompt_id="a", run_id="run-a", d_gt=0.1):
    return {
        "prompt_id": prompt_id, "run_id": run_id, "implementation": "firm_equation_controller_v1",
        "admission_totals": {"run_id": run_id, "definition": "once_only_test_event_admission_mass", "d_gt": d_gt},
    }


class ResumeTests(unittest.TestCase):
    def identity(self, **overrides):
        values = dict(model_path="org/model-a", model_name="model-a", max_new_tokens=256, dtype="bfloat16")
        values.update(overrides)
        return ranking_identity(argparse.Namespace(**values))

    def write(self, directory, rows):
        output = Path(directory) / "rankings.jsonl"
        output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return output

    def test_same_model_and_generation_settings_resume(self):
        identity = self.identity()
        with tempfile.TemporaryDirectory() as directory:
            output = self.write(directory, [{**current_record("a"), **identity}, {**current_record("b"), **identity}])
            self.assertEqual(load_done(output, identity), {"a", "b"})
            self.assertEqual(load_done(Path(directory) / "missing.jsonl", identity), set())

    def test_model_path_name_and_generation_settings_cannot_mix(self):
        identity = self.identity()
        with tempfile.TemporaryDirectory() as directory:
            output = self.write(directory, [{**current_record(), **identity}])
            for changed in ({"model_path": "org/model-b"}, {"model_name": "model-b"},
                            {"max_new_tokens": 128}, {"dtype": "float32"}):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    load_done(output, self.identity(**changed))

    def test_duplicate_malformed_and_unidentified_rankings_fail(self):
        identity = self.identity()
        row = {**current_record(), **identity}
        with tempfile.TemporaryDirectory() as directory:
            for rows in ([row, row], [{"prompt_id": "a", "model": "model-a"}], [{"prompt_id": "", **identity}]):
                output = self.write(directory, rows)
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    load_done(output, identity)
            output.write_text('{"prompt_id":', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_done(output, identity)

    def test_local_model_paths_are_canonical(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            path.mkdir()
            self.assertEqual(self.identity(model_path=str(path))["model_path"], str(path.resolve()))


class RecordContractTests(unittest.TestCase):
    def test_unknown_admission_risk_stays_unknown(self):
        row = current_record(d_gt=None)
        validate_record_contract(row)
        self.assertEqual(run_key(row), ("run_id", "run-a"))
        self.assertIsNone(aggregate_admission([row])[0])

    def test_baseline_records_without_ledger_preserve_unknown_risk(self):
        row = {"prompt_id": "baseline", "seed": 1, "admrisk": 0.8}
        validate_record_contract(row)
        self.assertEqual(run_key(row), ("seed", "1"))
        self.assertIsNone(aggregate_admission([row])[0])

    def test_supplied_admission_fields_are_validated(self):
        for key in ("run_id", "definition", "d_gt"):
            row = current_record()
            del row["admission_totals"][key]
            for validator in (validate_record_contract, run_key):
                with self.subTest(key=key, validator=validator.__name__), self.assertRaises(ValueError):
                    validator(row)
        for value in (-0.1, 1.1, float("nan"), True, "0.2"):
            row = current_record(d_gt=value)
            for validator in (validate_record_contract, run_key):
                with self.subTest(value=value, validator=validator.__name__), self.assertRaises(ValueError):
                    validator(row)
        row = current_record()
        row["admission_totals"]["run_id"] = "different"
        for validator in (validate_record_contract, run_key):
            with self.assertRaises(ValueError):
                validator(row)

    def test_shards_partition_current_records(self):
        rows = [current_record(str(i)) for i in range(6)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            for strategy in ("modulo", "hash"):
                shards = [{row["prompt_id"] for row in read_prompts(path, None, 2, index, strategy)} for index in range(2)]
                self.assertEqual(shards[0] | shards[1], {str(i) for i in range(6)})
                self.assertFalse(shards[0] & shards[1])

    def test_equal_run_metrics_and_once_only_admission(self):
        rows = []
        for index, run in enumerate(["run-a"] * 9 + ["run-b"]):
            value = float(run == "run-a")
            rows.append({**current_record(str(index), run, 0.1 if value else 0.3),
                         "seed": 1 if value else 2,
                         "dataset": "dataset", "model": "model", "condition": "random", "method": "firm",
                         "hit@10": value, "ndcg@10": value, "spurious@10": None,
                         "parsed_from_json": False, "seconds": 1.0})
        result = summarize_rows(rows)[0]
        self.assertEqual(result["hr@10"], 0.5)
        self.assertEqual(result["admrisk"], 0.2)
        self.assertIsNone(result["spurious@10"])
        self.assertEqual(result["n"], 10)

    def test_comparison_methods_keep_independent_metrics(self):
        firm = {**current_record(), "dataset": "data", "model": "model", "seed": 1,
                "condition": "random", "method": "firm", "hit@10": 1.0, "ndcg@10": 0.5,
                "spurious@10": None, "parsed_from_json": False, "seconds": 1.0}
        baseline = {**firm, "prompt_id": "baseline", "method": "llmrank_full", "hit@10": 0.0}
        baseline.pop("admission_totals")
        baseline.pop("implementation")
        baseline.pop("run_id")
        results = {row["method"]: row for row in summarize_rows([firm, baseline])}
        self.assertEqual(results["firm"]["admrisk"], 0.1)
        self.assertIsNone(results["llmrank_full"]["admrisk"])
        self.assertEqual(results["llmrank_full"]["hr@10"], 0.0)

    def test_table_rejects_undefined_risk_numbers(self):
        row = {"method": "firm", "condition": "random", "admrisk": "0.1"}
        with self.assertRaises(ValueError):
            validate_summary([row])
        row["admrisk"] = ""
        validate_summary([row])


class CompletionTests(unittest.TestCase):
    def test_exactly_one_ranking_per_prompt_is_complete(self):
        prompts = [{"prompt_id": "a"}, {"prompt_id": "b"}]
        self.assertTrue(completion_audit(prompts, list(reversed(prompts)))["complete"])
        self.assertFalse(completion_audit([], [])["complete"])

    def test_missing_extra_duplicate_and_invalid_ids_are_incomplete(self):
        a, b = {"prompt_id": "a"}, {"prompt_id": "b"}
        for prompts, rankings in (([a, b], [a]), ([a], [a, b]), ([a], [a, a]),
                                  ([a, a], [a]), ([a, {}], [a]), ([a], [a, {}]),
                                  ([{"prompt_id": 1}], [{"prompt_id": 1}])):
            with self.subTest(prompts=prompts, rankings=rankings):
                self.assertFalse(completion_audit(prompts, rankings)["complete"])


if __name__ == "__main__":
    unittest.main()
