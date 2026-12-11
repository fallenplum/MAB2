"""CPU-only regression of the CV1 scorer against six synthetic worker outputs."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from infer import evaluate_batch
from summarize import score


class SyntheticEngine:
    def generate(self, requests, role, batch_key, seed=None):
        return [dict(role=role, text="amber east", input_tokens=12, output_tokens=3,
                     allocated_generation_seconds=0.5, allocated_service_seconds=1,
                     reached_token_limit=False, batch_id=batch_key, sample_seed=seed)
                for _ in requests]


class CostRegression(unittest.TestCase):
    def save(self, name, rows):
        (self.root / (name + ".jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        panel = [dict(id=str(i), question="Fixture?", context="Synthetic") for i in range(64)]
        self.save("panel", panel)
        self.save("key", [dict(id=row["id"], answer="amber east") for row in panel])
        (self.root / "execution.json").write_text(json.dumps({
            "attempts": [{"seconds": 12, "returncode": 1}, {"seconds": 19, "returncode": 0}],
            "preflight_seconds": 5}), encoding="utf-8")
        successes = {"direct": {1, 5}, "independent": {1, 5}, "relay": {1, 2, 3, 4},
                     "relay_a": {0, 5}, "relay_b": {0, 5}, "strong": set(range(64))}
        self.rows = {}
        relay_cache = {}
        for cell, correct in successes.items():
            args = SimpleNamespace(strategy="direct" if cell == "strong" else cell,
                                   model=f"Qwen2.5-{'3B' if cell == 'strong' else '0.5B'}-Instruct",
                                   inference_code="fixture", quantization="none", seed=3)
            rows = evaluate_batch(SyntheticEngine(), panel, args, relay_cache)
            for i, row in enumerate(rows):
                row["prediction"] = "amber east" if i in correct else "other"
            if cell == "relay":
                relay_cache = {row["id"]: row for row in rows}
            self.save(cell, rows)
            self.rows[cell] = rows

    def test_valid_cached_costs_and_outcomes(self):
        result = score(self.root)
        for cell in ("relay_a", "relay_b"):
            service, fresh = (result["systems"][cell][key] for key in ("service", "new_execution"))
            self.assertEqual((service["calls"], fresh["calls"]), (128, 64))
            self.assertEqual((service["input_tokens"], fresh["input_tokens"]), (1536, 768))
        self.assertTrue(result["predefined_quality_gate_passed"])
        self.assertEqual(result["interaction_em_counts"], {-2: 1, 2: 1, 1: 3, -1: 1, 0: 58})
        for edge in ("a", "b"):
            self.assertEqual(result["edges"][edge]["strict_sign_flips"], 2)
        self.assertAlmostEqual(result["total_gpu_process_hours_including_preflight"], 0.01)

    def test_cache_misclassified_as_new(self):
        row = self.rows["relay_a"][0]
        row["calls"].insert(0, row["reused_note_calls"].pop())
        row["incremental_calls"] += 1
        self.save("relay_a", self.rows["relay_a"])
        with self.assertRaisesRegex(ValueError, "incorrect incremental cost attribution"):
            score(self.root)

    def test_altered_inherited_price(self):
        self.rows["relay_b"][0]["reused_note_calls"][0]["input_tokens"] += 100
        self.save("relay_b", self.rows["relay_b"])
        with self.assertRaisesRegex(ValueError, "altered inherited note or price"):
            score(self.root)

    def test_wrong_declared_count(self):
        self.rows["independent"][0]["service_calls"] -= 1
        self.save("independent", self.rows["independent"])
        with self.assertRaisesRegex(ValueError, "inconsistent reported call count"):
            score(self.root)

    def test_missing_row(self):
        self.save("relay_a", self.rows["relay_a"][:-1])
        with self.assertRaisesRegex(ValueError, "incomplete relay_a"):
            score(self.root)

    def test_gate_rejects_em_and_f1_shortfalls(self):
        independent = self.rows["independent"]
        independent[6]["prediction"] = "amber east"
        self.save("independent", independent)
        self.assertFalse(score(self.root)["predefined_quality_gate_passed"])
        for row in independent[6:16]:
            row["prediction"] = "amber"
        self.save("independent", independent)
        result = score(self.root)
        marginal = result["relay_vs"]["independent"]
        self.assertEqual(marginal["em_delta_pp"], 3.125)
        self.assertLess(marginal["f1_delta_pp"], 0)
        self.assertFalse(result["predefined_quality_gate_passed"])


if __name__ == "__main__":
    unittest.main()
