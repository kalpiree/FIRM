import inspect
import json
import math
import unittest

from firm_blackbox_llm.firm_core import Event, FIRMConfig, FIRMController, PoincareKernel, predictable_eta


class KernelTests(unittest.TestCase):
    def test_poincare_distance_against_independent_acosh_formula(self):
        points = {"a": [0.1, 0.2], "b": [-0.2, 0.3]}
        kernel = PoincareKernel(points, curvature=2.0, sigma=0.7)
        square = sum((a - b) ** 2 for a, b in zip(points["a"], points["b"]))
        norms = [sum(x * x for x in points[key]) for key in ("a", "b")]
        distance = math.acosh(1 + 4 * square / ((1 - 2 * norms[0]) * (1 - 2 * norms[1]))) / math.sqrt(2)
        self.assertAlmostEqual(kernel.distance("a", "b"), distance, places=14)
        self.assertAlmostEqual(kernel("a", "b"), math.exp(-(distance ** 2) / (2 * 0.7 ** 2)), places=14)
        self.assertEqual(kernel("a", "a"), 1.0)
        points["a"][0] = 100
        self.assertAlmostEqual(kernel.distance("a", "b"), distance, places=14)

    def test_no_missing_embedding_fallback_and_invalid_geometry_rejected(self):
        for points in ({}, {"a": [1.0]}, {"a": [float("nan")]}, {"a": [0.1], "b": [0.1, 0.2]}):
            with self.subTest(points=points), self.assertRaises(ValueError):
                PoincareKernel(points)
        with self.assertRaises(ValueError):
            PoincareKernel({"a": [0.0]})("a", "missing")


class ControllerTests(unittest.TestCase):
    def kernel(self, sigma=0.5):
        return PoincareKernel({"a": [0.0], "b": [0.2], "c": [0.9]}, sigma=sigma)

    def controller(self, **kwargs):
        options = dict(policies=(0.0, 0.2), lambda_h=0.5, theta=0.5,
                       alpha=0.5, eta_max=1.0, m_v=1)
        options.update(kwargs)
        config = FIRMConfig(**options)
        return FIRMController(config, self.kernel(), {p: i for i, p in enumerate(config.policies)})

    def seed(self, controller):
        controller.initialize_history([Event("history", "u", "a", 0)])

    def test_candidate_weight_equation_with_explicit_feedback_strength(self):
        controller = self.controller(policies=(0.1, 0.3), lambda_h=0.8)
        self.seed(controller)
        result = controller.process_round([Event("x", "u", "b", 1, feedback_strength=0.6)])
        record = result["events"][0]
        distance = 2 * math.atanh(0.2)
        support = 0.6 * math.exp(-(distance ** 2) / (2 * 0.5 ** 2))
        self.assertAlmostEqual(record["support"], support)
        for policy in controller.config.policies:
            self.assertAlmostEqual(record["candidate_weights"][str(policy)], max(0, min(1, (support - policy) / (0.8 - policy))))

    def test_fallback_is_only_provisional_and_retention_matches_equation(self):
        controller = self.controller(gamma_r=0.7)
        self.seed(controller)
        first = controller.process_round([Event("x", "u", "b", 1)])
        self.assertFalse(first["committed"])
        self.assertEqual(controller.get_context("u")[0]["event_id"], "history")
        second = controller.process_round([Event("y", "u", "c", 2)])
        expected = (controller.kernel("c", "a") + 0.7 * controller.kernel("c", "b")) / 1.7
        self.assertAlmostEqual(second["events"][0]["support"], expected)
        self.assertEqual(first["committed_weights"], {"x": 0.0})

    def test_same_round_events_do_not_support_each_other(self):
        controller = self.controller()
        result = controller.process_round([Event("one", "u", "a", 1), Event("two", "u", "a", 1)])
        self.assertEqual([record["support"] for record in result["events"]], [0.0, 0.0])
        self.assertEqual(result["validated_events"], [])

    def test_delayed_validation_uses_all_observed_feedback_and_round_decay(self):
        controller = self.controller(m_v=2, gamma_v=0.5)
        controller.process_round([Event("old", "u", "a", 1)])
        controller.process_round([Event("other", "other-user", "c", 2)])
        result = controller.process_round([Event("first-followup", "u", "b", 3, 0.25)])
        self.assertEqual(result["newly_validated_event_ids"], [])
        result = controller.process_round([Event("second-followup", "u", "a", 6, 0.75)])
        old = result["validated_events"][0]
        expected = (0.5 ** 1 * 0.25 * controller.kernel("a", "b") + 0.5 ** 4 * 0.75) / (1e-12 + 0.5 ** 1 * 0.25 + 0.5 ** 4 * 0.75)
        self.assertAlmostEqual(old["delayed_support"], expected)
        self.assertEqual(old["followup_count"], 2)
        self.assertEqual(old["validation_round"], 6)
        following = controller.process_round([Event("third-followup", "u", "c", 7)])
        self.assertNotIn("old", following["newly_validated_event_ids"])

    def test_zero_strength_is_observable_followup_but_supplies_no_support(self):
        controller = self.controller()
        controller.process_round([Event("old", "u", "a", 1)])
        result = controller.process_round([Event("followup", "u", "a", 2, 0.0)])
        self.assertEqual(result["newly_validated_event_ids"], ["old"])
        self.assertEqual(result["validated_events"][0]["validation_label"], 0)

    def test_batch_validation_includes_complete_triggering_round(self):
        controller = self.controller(m_v=1)
        controller.process_round([Event("old", "u", "a", 1)])
        result = controller.process_round([Event("x", "u", "a", 2), Event("y", "u", "c", 2)])
        validated = result["validated_events"][0]
        self.assertEqual(validated["followup_count"], 2)
        self.assertAlmostEqual(validated["delayed_support"], (1 + controller.kernel("a", "c")) / (2 + 1e-12))

    def test_global_policy_risk_uses_frozen_arrival_mass_not_user_average(self):
        controller = self.controller(policies=(0.0,), lambda_h=1.0)
        controller.initialize_history([Event("h1", "u", "a", 0), Event("h2", "v", "a", 0)])
        first = controller.process_round([Event("x", "u", "a", 1), Event("y", "v", "b", 1)])
        arrival_weight = first["events"][1]["candidate_weights"]["0.0"]
        second = controller.process_round([Event("follow1", "u", "a", 2), Event("follow2", "v", "c", 2)])
        audit = second["policies"]["0.0"]
        self.assertAlmostEqual(audit["risk"], arrival_weight / (1 + arrival_weight))
        self.assertAlmostEqual(audit["validated_admitted_mass"], 1 + arrival_weight)
        self.assertAlmostEqual(second["validated_events"][1]["candidate_weights"]["0.0"], arrival_weight)
        self.assertNotAlmostEqual(audit["risk"], 0.5)

    def test_certification_product_threshold_and_cached_utility_selection(self):
        controller = self.controller()
        self.seed(controller)
        for round_number in range(1, 7):
            result = controller.process_round([Event(str(round_number), "u", "a", round_number)])
            expected_log = max(0, round_number - 2) * math.log(1.5)
            self.assertAlmostEqual(result["policies"]["0.0"]["log_e"], expected_log)
            self.assertEqual(result["certification_threshold"], 4.0)
            if round_number < 6:
                self.assertIsNone(result["selected_policy"])
        self.assertEqual(result["selected_policy"], 0.2)
        self.assertTrue(result["committed"])
        self.assertEqual(result["committed_weights"], {"6": 1.0})
        self.assertEqual(controller.total_admitted_weight, 1.0)
        self.assertEqual([event["event_id"] for event in controller.get_context("u")], ["history", "6"])

    def test_current_feasibility_blocks_even_a_still_certified_candidate(self):
        controller = self.controller()
        self.seed(controller)
        for round_number in range(1, 21):
            controller.process_round([Event(str(round_number), "u", "a", round_number)])
        before = controller.get_context("u")
        result = controller.process_round([Event("bad", "u", "c", 21)])
        self.assertEqual(result["certified_policies"], [0.0, 0.2])
        self.assertEqual(result["feasible_policies"], [])
        self.assertFalse(result["committed"])
        self.assertEqual(result["policies"]["0.0"]["risk"], 1.0)
        self.assertEqual([event["event_id"] for event in controller.get_context("u")], [event["event_id"] for event in before])

    def test_arrival_and_committed_weights_never_rewritten_by_later_outcomes(self):
        controller = self.controller()
        self.seed(controller)
        controller.process_round([Event("early", "u", "a", 1)])
        original = controller.event_records[-1]
        for round_number in range(2, 10):
            controller.process_round([Event(str(round_number), "u", "a", round_number)])
        early = next(record for record in controller.event_records if record["event_id"] == "early")
        self.assertEqual(early["candidate_weights"], original["candidate_weights"])
        self.assertEqual(early["committed_weight"], original["committed_weight"])
        self.assertFalse(early["committed"])
        self.assertEqual(early["validation_label"], 1)
        early["candidate_weights"]["0.0"] = 100
        self.assertEqual(next(record for record in controller.event_records if record["event_id"] == "early")["candidate_weights"]["0.0"], 1.0)

    def test_eta_is_previous_only_and_current_outcome_cannot_change_it(self):
        safe, unsafe = self.controller(), self.controller()
        for controller in (safe, unsafe):
            self.seed(controller)
            controller.process_round([Event("one", "u", "a", 1)])
            first_validation = controller.process_round([Event("two", "u", "a", 2)])
            self.assertEqual(first_validation["policies"]["0.0"]["eta"], 0.0)
        good = safe.process_round([Event("three", "u", "a", 3)])["policies"]["0.0"]
        bad = unsafe.process_round([Event("three", "u", "c", 3)])["policies"]["0.0"]
        self.assertEqual(good["eta"], bad["eta"])
        self.assertEqual(good["eta"], 1.0)
        self.assertNotEqual(good["risk"], bad["risk"])

    def test_zero_mass_never_increases_monitor_or_certifies(self):
        controller = self.controller()
        controller.process_round([Event("first", "u", "a", 1)])
        result = controller.process_round([Event("next", "u", "a", 2)])
        for audit in result["policies"].values():
            self.assertEqual(audit["validated_admitted_mass"], 0.0)
            self.assertEqual(audit["risk"], 0.0)
            self.assertEqual(audit["eta"], 0.0)
            self.assertEqual(audit["log_e"], 0.0)
            self.assertFalse(audit["monitor_updated"])
            self.assertFalse(audit["certified"])

    def test_controller_exposes_no_ground_truth_field_and_output_is_finite_json(self):
        self.assertEqual(set(inspect.signature(Event).parameters), {"event_id", "user_id", "item_id", "round", "feedback_strength"})
        with self.assertRaises(TypeError):
            Event("event", "u", "a", 1, source="injected")
        controller = self.controller()
        result = controller.process_round([Event("event", "u", "a", 1)])
        json.dumps(result, allow_nan=False)

    def test_parameters_utilities_and_duplicate_events_fail_closed(self):
        config = FIRMConfig(policies=(0.0, 0.2), lambda_h=0.5)
        for utilities in ({}, {0.0: 1.0}, {0.0: 1.0, 0.2: float("nan")}, {0.0: 1, 0.2: 1, 0.3: 1}):
            with self.subTest(utilities=utilities), self.assertRaises(ValueError):
                FIRMController(config, self.kernel(), utilities)
        with self.assertRaises(ValueError):
            FIRMConfig(policies=(0.5,), lambda_h=0.5)
        with self.assertRaises(TypeError):
            FIRMConfig(policies=(0.1,), lambda_h=0.5, unknown=1)
        controller = self.controller()
        controller.process_round([Event("x", "u", "a", 1)])
        with self.assertRaises(ValueError):
            controller.process_round([Event("x", "u", "a", 2)])
        with self.assertRaises(ValueError):
            controller.process_round([Event("new", "u", "a", 1)])
        with self.assertRaises(ValueError):
            controller.process_round([Event("new", "u", "a", 2), Event("newer", "u", "missing", 2)])
        self.assertEqual(len(controller.event_records), 1)

    def test_context_budget_returns_chronological_committed_events(self):
        controller = self.controller()
        controller.initialize_history([Event("old", "u", "a", -2), Event("middle", "u", "b", -1), Event("new", "u", "c", 0)])
        self.assertEqual([event["event_id"] for event in controller.get_context("u", 2)], ["middle", "new"])
        self.assertEqual(controller.get_context("u", 0), [])
        self.assertEqual([event["event_id"] for event in controller.get_context("u", 2, round_number=20)], ["middle", "new"])
        with self.assertRaises(ValueError):
            controller.get_context("u", 2, round_number=0)


class EtaTests(unittest.TestCase):
    def test_closed_form_interior_maximizer(self):


        self.assertAlmostEqual(predictable_eta([0.0, 0.6], theta=0.4, eta_max=1.5), 1.25)
        self.assertEqual(predictable_eta([], 0.4, 1.5), 0.0)
        self.assertEqual(predictable_eta([0.4, 0.4], 0.4, 1.5), 0.0)
        self.assertEqual(predictable_eta([1.0], 0.4, 1.5), 0.0)


class AblationTests(unittest.TestCase):
    def config(self, **kwargs):
        values = dict(policies=(0.0, 0.2), lambda_h=0.5, theta=0.5,
                      alpha=0.5, eta_max=1.0, m_v=1)
        values.update(kwargs)
        return FIRMConfig(**values)

    def kernel(self):
        return PoincareKernel({"a": [0.0], "b": [0.2], "c": [0.9]}, sigma=0.5)

    def test_default_and_explicit_full_remain_identical(self):
        config = self.config()
        default = FIRMController(config, self.kernel(), {0.0: 0.1, 0.2: 0.9})
        explicit = FIRMController(config, self.kernel(), {0.0: 0.1, 0.2: 0.9}, variant="full")
        for controller in (default, explicit):
            controller.initialize_history([Event("h", "u", "a", 0)])
        for round_number in range(1, 9):
            event = Event(str(round_number), "u", "a", round_number)
            self.assertEqual(default.process_round([event]), explicit.process_round([event]))
        with self.assertRaises(ValueError):
            FIRMController(config, self.kernel(), {0.0: 0.1, 0.2: 0.9}, variant="unknown")

    def test_cosine_uses_raw_cosine_for_weighting_and_delayed_evidence(self):
        kernel = PoincareKernel({"a": [0.2, 0.0], "b": [0.2, 0.2], "c": [-0.2, 0.0]}, sigma=0.5)
        controller = FIRMController(self.config(), kernel, {0.0: 0.1, 0.2: 0.9}, variant="care_euclidean")
        controller.initialize_history([Event("h", "u", "a", 0)])
        first = controller.process_round([Event("first", "u", "b", 1)])
        self.assertEqual(first["variant"], "cosine")
        self.assertAlmostEqual(first["events"][0]["support"], 1 / math.sqrt(2))
        self.assertNotAlmostEqual(first["events"][0]["support"], kernel("a", "b"))
        second = controller.process_round([Event("next", "u", "c", 2)])
        self.assertAlmostEqual(second["validated_events"][0]["delayed_support"], -1 / math.sqrt(2) / (1 + 1e-12))
        self.assertEqual(second["validated_events"][0]["validation_label"], 0)
        self.assertEqual(second["events"][0]["support"], 0.0)
        zero = FIRMController(self.config(), self.kernel(), {0.0: 0.1, 0.2: 0.9}, variant="cosine")
        with self.assertRaisesRegex(ValueError, "nonzero"):
            zero.initialize_history([Event("h", "u", "a", 0)])

    def test_no_retention_uses_only_committed_mass(self):
        config = self.config()
        controller = FIRMController(config, self.kernel(), {0.0: 0.1, 0.2: 0.9}, variant="care_no_retention")
        controller.initialize_history([Event("h", "u", "a", 0)])
        first = controller.process_round([Event("first", "u", "b", 1)])
        self.assertFalse(first["committed"])
        second = controller.process_round([Event("next", "u", "c", 2)])
        self.assertAlmostEqual(second["events"][0]["support"], controller.kernel("c", "a"))
        self.assertEqual(second["variant"], "no_retention")

    def test_binary_weights_use_inclusive_existing_lower_thresholds(self):
        config = self.config(policies=(0.5, 0.6), lambda_h=0.8)
        controller = FIRMController(config, self.kernel(), {0.5: 0.1, 0.6: 0.9}, variant="care_binary_weight")
        controller.initialize_history([Event("h", "u", "a", 0)])
        first = controller.process_round([Event("first", "u", "a", 1, 0.6)])
        self.assertEqual(first["events"][0]["candidate_weights"], {"0.5": 1.0, "0.6": 1.0})
        second = controller.process_round([Event("next", "u", "a", 2, 0.599)])
        self.assertEqual(second["events"][0]["candidate_weights"], {"0.5": 1.0, "0.6": 0.0})

    def test_no_delayed_validation_is_weighting_only_without_risk_or_certification(self):
        controller = FIRMController(self.config(), self.kernel(), {0.0: 0.1, 0.2: 0.9}, variant="care_no_delayed_validation")
        controller.initialize_history([Event("h", "u", "a", 0)])
        for round_number, item_id in enumerate(("a", "c", "a"), start=1):
            result = controller.process_round([Event(str(round_number), "u", item_id, round_number)])
            self.assertEqual(result["selected_policy"], 0.2)
            self.assertFalse(result["risk_available"])
            self.assertFalse(result["certification_enabled"])
            self.assertFalse(result["delayed_validation_enabled"])
            self.assertEqual(result["validated_events"], [])
            self.assertEqual(result["pending_events"], 0)
            self.assertEqual(result["certified_policies"], [])
            for policy in result["policies"].values():
                self.assertIsNone(policy["risk"])
                self.assertFalse(policy["certified"])
                self.assertFalse(policy["monitor_updated"])
                self.assertEqual(policy["log_e"], 0.0)

    def test_no_anytime_uses_current_risk_without_sequential_evidence(self):
        controller = FIRMController(self.config(), self.kernel(), {0.0: 0.1, 0.2: 0.9}, variant="care_no_anytime")
        controller.initialize_history([Event("h", "u", "a", 0)])
        first = controller.process_round([Event("first", "u", "a", 1)])
        self.assertTrue(first["committed"])
        self.assertEqual(first["selected_policy"], 0.2)
        self.assertFalse(first["certification_enabled"])
        second = controller.process_round([Event("next", "u", "c", 2)])
        self.assertFalse(second["committed"])
        self.assertEqual(second["policies"]["0.0"]["risk"], 1.0)
        self.assertEqual(second["policies"]["0.0"]["log_e"], 0.0)
        self.assertFalse(second["policies"]["0.0"]["monitor_updated"])
        self.assertIsNone(second["certification_threshold"])

    def test_no_utility_selects_lowest_current_risk_within_certified_set(self):
        config = self.config(policies=(0.0, 0.6), lambda_h=0.9)
        without = FIRMController(config, self.kernel(), {0.0: 1.0, 0.6: 0.0}, variant="care_no_utility")
        full = FIRMController(config, self.kernel(), {0.0: 1.0, 0.6: 0.0})
        for controller in (without, full):
            controller.initialize_history([Event("h1", "u", "a", 0), Event("h2", "v", "a", 0)])
            for round_number in range(1, 8):
                controller.process_round([Event(f"u{round_number}", "u", "a", round_number),
                                          Event(f"v{round_number}", "v", "a", round_number)])
            controller.process_round([Event("u8", "u", "a", 8), Event("v8", "v", "b", 8)])
        events = [Event("u9", "u", "a", 9), Event("v9", "v", "c", 9)]
        low_risk, high_utility = without.process_round(events), full.process_round(events)
        self.assertEqual(low_risk["certified_policies"], [0.0, 0.6])
        self.assertEqual(low_risk["feasible_policies"], [0.0, 0.6])
        self.assertLess(low_risk["policies"]["0.6"]["risk"], low_risk["policies"]["0.0"]["risk"])
        self.assertEqual(low_risk["selected_policy"], 0.6)
        self.assertEqual(high_utility["selected_policy"], 0.0)

    def test_profile_is_opt_in_and_partitions_actual_controller_time(self):
        config = self.config()
        normal = FIRMController(config, self.kernel(), {0.0: 0.1, 0.2: 0.9})
        measured = FIRMController(config, self.kernel(), {0.0: 0.1, 0.2: 0.9}, profile=True)
        event = Event("first", "u", "a", 1)
        unprofiled, profiled = normal.process_round([event]), measured.process_round([event])
        self.assertNotIn("timings_ms", unprofiled)
        timings = profiled.pop("timings_ms")
        self.assertEqual(unprofiled, profiled)
        self.assertEqual(set(timings), {"evidence_weighting", "delayed_validation", "policy_monitor_selection", "commit", "total"})
        self.assertTrue(all(value >= 0 and math.isfinite(value) for value in timings.values()))
        self.assertAlmostEqual(sum(value for key, value in timings.items() if key != "total"), timings["total"], places=7)


if __name__ == "__main__":
    unittest.main()
