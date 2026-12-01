"""Boundary correctness, original-U compatibility and offline CLI integration."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conditional_selection import analyze_weight_intervals, filter_confirmed_constraints
from run_algorithm import RecordedResponseClient, load_config, main
from utility_algorithm import UtilityExperiment


def settings(**updates):
    result = {"field": "arrival_seconds", "min_weight": None, "max_weight": 0,
              "price_field": "price", "currency": "CNY", "seconds_per_hour": 3600,
              "scope_note": "Synthetic test: all other relevant attributes are equal."}
    result.update(updates)
    return result


def flights(rows=None):
    return pd.DataFrame(rows or [
        {"unique_id": "A", "price": 650, "arrival_seconds": 64800},
        {"unique_id": "B", "price": 500, "arrival_seconds": 72000},
    ])


def analyze(df, **updates):
    return analyze_weight_intervals(df, {"price": -1, "arrival_seconds": -0.5}, settings(**updates))


def interval_winners(result, value):
    value = Fraction(value)
    return sorted(r["winner_idx"] for r in result["regions"]
                  if (r["min_weight"] is None or value >= Fraction(r["min_weight"]))
                  and (r["max_weight"] is None or value <= Fraction(r["max_weight"])))


class IntervalTests(unittest.TestCase):
    def test_original_two_flight_example(self):
        result = analyze(flights())
        self.assertEqual(interval_winners(result, -2), [0])
        self.assertEqual(interval_winners(result, 0), [1])
        self.assertEqual(interval_winners(result, -1), [0, 1])
        self.assertEqual(result["boundaries"][0]["arrival_value_per_hour"], "75")
        self.assertEqual(result["boundaries"][0]["tradeoffs"], [
            {"earlier_idx": 0, "later_idx": 1, "hours_earlier": "2", "extra_price": "150"}])
        self.assertEqual(result["regions"][0]["arrival_value_per_hour"],
                         {"min": "75", "max": None, "currency": "CNY"})

    def test_middle_compromise_is_not_lost(self):
        df = pd.concat([flights(), pd.DataFrame([
            {"unique_id": "C", "price": 550, "arrival_seconds": 68400}])], ignore_index=True)
        result = analyze(df)
        self.assertEqual(interval_winners(result, -1), [2])
        self.assertEqual({b["arrival_value_per_hour"] for b in result["boundaries"]}, {"50", "100"})

    def test_point_only_optimum_and_three_way_tie(self):
        df = pd.concat([flights(), pd.DataFrame([
            {"unique_id": "C", "price": 575, "arrival_seconds": 68400}])], ignore_index=True)
        result = analyze(df)
        middle = next(r for r in result["regions"] if r["winner_idx"] == 2)
        self.assertEqual((middle["min_weight"], middle["max_weight"]), ("-1", "-1"))
        self.assertEqual(result["boundaries"][0]["winner_indices"], [0, 1, 2])

    def test_non_supported_compromise_is_excluded(self):
        df = pd.concat([flights(), pd.DataFrame([
            {"unique_id": "C", "price": 600, "arrival_seconds": 68400}])], ignore_index=True)
        self.assertEqual({r["winner_idx"] for r in analyze(df)["regions"]}, {0, 1})

    def test_duplicate_attributes_keep_both_candidates(self):
        df = flights()
        df.loc[7] = ["A2", 650, 64800]
        self.assertEqual(interval_winners(analyze(df), -2), [0, 7])

    def test_constant_column_and_single_candidate(self):
        df = flights()
        df["arrival_seconds"] = 72000
        result = analyze(df)
        self.assertEqual(result["status"], "invariant")
        self.assertEqual(interval_winners(result, -100), [1])
        self.assertFalse(result["money_conversion_available"])
        self.assertEqual(analyze(df.iloc[:1])["status"], "invariant")

    def test_equal_prices_retain_tie_at_zero(self):
        df = flights()
        df["price"] = 500
        result = analyze(df)
        self.assertEqual(interval_winners(result, -1), [0])
        self.assertEqual(interval_winners(result, 0), [0, 1])

    def test_finite_domain_and_positive_weights(self):
        result = analyze(flights(), min_weight=-0.75, max_weight=-0.25)
        self.assertEqual(result["status"], "invariant")
        self.assertEqual(interval_winners(result, Fraction(-1, 2)), [1])
        positive = analyze(flights(), min_weight=0, max_weight=2)
        self.assertFalse(positive["money_conversion_available"])
        self.assertEqual(interval_winners(positive, 1), [1])

    def test_cross_day_arrival_uses_elapsed_seconds(self):
        df = flights([
            {"price": 650, "arrival_seconds": 23 * 3600},
            {"price": 500, "arrival_seconds": 25 * 3600},
        ])
        self.assertEqual(analyze(df)["boundaries"][0]["arrival_value_per_hour"], "75")

    def test_money_conversion_not_claimed_for_varying_background_preferences(self):
        df = flights()
        df["quality"] = [1, 2]
        result = analyze_weight_intervals(df, {"price": -1, "arrival_seconds": -.5, "quality": 1}, settings())
        self.assertFalse(result["money_conversion_available"])
        self.assertNotIn("arrival_value_per_hour", result["regions"][0])

    def test_non_finite_data_and_bad_settings_are_rejected(self):
        for value in (float("nan"), float("inf"), "bad"):
            df = flights().astype(object)
            df.loc[0, "price"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                analyze(df)
        for updates in ({"min_weight": 1, "max_weight": 0}, {"field": "missing"},
                        {"seconds_per_hour": 0}, {"scope_note": ""}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                analyze(flights(), **updates)
        with self.assertRaises(ValueError):
            analyze(flights().iloc[:0])

    def test_intervals_against_direct_scoring_on_random_data(self):
        # Independent oracle: score all candidates directly, without inequalities.
        for seed in range(25):
            rng = random.Random(seed)
            df = pd.DataFrame({"price": [rng.randrange(10, 50) for _ in range(7)],
                               "arrival_seconds": [rng.randrange(4) * 3600 for _ in range(7)],
                               "quality": [rng.randrange(5) for _ in range(7)]})
            weights = {"price": -1, "arrival_seconds": -.5, "quality": .3}
            result = analyze_weight_intervals(df, weights, settings(min_weight=-3, max_weight=1))
            samples = {Fraction(n, 8) for n in range(-24, 9)}
            samples.update(Fraction(b["weight"]) for b in result["boundaries"])
            for value in samples:
                scores = []
                for _, row in df.iterrows():
                    score = Fraction(0)
                    for column, weight in weights.items():
                        span = int(df[column].max() - df[column].min())
                        normalized = (Fraction(int(row[column] - df[column].min()), span)
                                      if span else Fraction(0))
                        score += normalized * (value if column == "arrival_seconds" else Fraction(str(weight)))
                    scores.append(score)
                expected = [i for i, score in enumerate(scores) if score == max(scores)]
                self.assertEqual(interval_winners(result, value), expected, (seed, value))


class FilterTests(unittest.TestCase):
    def test_numeric_and_category_filters_keep_source_indices(self):
        df = flights()
        df["origin"] = ["ITH", "SYR"]
        selected = filter_confirmed_constraints(df, [
            {"field": "price", "op": "<=", "value": 600},
            {"field": "origin", "op": "in", "value": ["ITH", "SYR"]},
        ])
        self.assertEqual(list(selected.index), [1])
        self.assertEqual(len(df), 2)

    def test_invalid_constraints_do_not_silently_pass(self):
        for rule in ({"field": "missing", "op": "<=", "value": 3},
                     {"field": "price", "op": "<>", "value": 3},
                     {"field": "price", "op": "in", "value": []}):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                filter_confirmed_constraints(flights(), [rule])


class IntegrationTests(unittest.TestCase):
    def test_utility_original_loop_and_opt_in_extension(self):
        class Prompt:
            def format(self, **kwargs):
                return "test"

            def parse_response(self, text):
                return json.loads(text)

        for enabled in (False, True):
            client = RecordedResponseClient(str(ROOT / "tests/fixtures/conditional_utility_responses.json"), 1)
            config = {"solutions_df": flights(), "metric_columns": ["price", "arrival_seconds"],
                      "llm_client": client, "prompt_template": Prompt(), "iterations": 1}
            if enabled:
                config["conditional_selection"] = settings()
            algo = UtilityExperiment(config)
            result = algo.run()
            self.assertEqual(result["final_winner_idx"], 1)
            self.assertEqual(client.call_count, 1)  # extension adds no model calls
            self.assertEqual("conditional_recommendations" in result, enabled)
            if enabled:
                self.assertEqual(result["conditional_recommendations"]["candidate_count"], 2)

    def test_original_cli_round_trip_without_live_api(self):
        for enabled in (False, True):
            with self.subTest(conditional=enabled), tempfile.TemporaryDirectory() as directory:
                command = [sys.executable, str(ROOT / "run_algorithm.py"), "--algo", "utility",
                           "--scenario", "conditional_flights", "--iterations", "1",
                           "--responses-file", str(ROOT / "tests/fixtures/conditional_utility_responses.json"),
                           "--output-root", directory]
                if enabled:
                    command.append("--conditional")
                process = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=30)
                self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
                files = list(Path(directory).glob("*.json"))
                self.assertEqual(len(files), 1)
                payload = json.loads(files[0].read_text())
                self.assertEqual(payload["meta"]["external_api_calls"], 0)
                self.assertEqual(payload["meta"]["api_model"], "recorded")
                self.assertEqual("conditional_recommendations" in payload["results"], enabled)
                if enabled:
                    self.assertIsNone(payload["meta"]["nar"])
                    self.assertIn("条件推荐：", process.stdout)
                    self.assertIn("75 CNY/小时", process.stdout)
                    self.assertEqual(payload["results"]["conditional_recommendations"]["source_row_indices"], [0, 1])

    def test_no_feasible_candidate_stops_before_client_creation(self):
        config = load_config("conditional_flights")
        config["conditional_selection"]["confirmed_constraints"] = [
            {"field": "price", "op": "<=", "value": 0}]
        with patch("sys.argv", ["run_algorithm.py", "--algo", "utility", "--scenario",
                                "conditional_flights", "--conditional"]), \
                patch("run_algorithm.load_config", return_value=config), \
                patch("run_algorithm.create_client") as create:
            with self.assertRaisesRegex(ValueError, "No candidate"):
                main()
            create.assert_not_called()

    def test_recorded_responses_cannot_run_out_silently(self):
        with self.assertRaises(ValueError):
            RecordedResponseClient(str(ROOT / "tests/fixtures/conditional_utility_responses.json"), 2)


if __name__ == "__main__":
    unittest.main()
