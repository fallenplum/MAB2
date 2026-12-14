"""CPU-only selection tests. No test rows are part of the experiment."""
from dataclasses import replace
from math import fsum
import unittest
from audit import History, PRIORITIES, priorities, select, evaluate
from score import cost
from test_jr import fake_panel


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.h = History("which singer", "singer pearl shared 1974", "singer pearl shared 1974",
                         "singer pearl shared", ("pearl",)*3, 8, 100)

    def test_exclusions_and_exact_copy(self):
        p = priorities(self.h)
        self.assertEqual(p["evidence"], .5)
        self.assertEqual(p["overlap"], .75)
        self.assertEqual(p["copy"], 1)
        self.assertEqual(priorities(replace(self.h, b="pearls shared"))["copy"], 0)
        self.assertEqual(priorities(replace(self.h, answers=("",)*3))["copy"], 0)
        self.assertEqual(priorities(replace(self.h, a="singer pearl", b="singer pearl"))["evidence"], 0)
        with self.assertRaises(ValueError):
            select({"x": replace(self.h, answers=("gold",)*4)})

    def test_all_remainders_stay(self):
        data = {str(i): replace(self.h, reservation=100+i) for i in range(11)}
        data["excluded"] = replace(self.h, answers=("yes", "no", "yes"))
        p = select(data)
        self.assertEqual((p["eligible"], p["queries"], p["cap_tokens"]), (11, 2, 215))
        self.assertEqual(p["weights"]["cheapest"]["0"], 1.)
        self.assertEqual(p["weights"]["cheapest"]["6"], 1.)
        self.assertEqual(p["weights"]["evidence"]["0"], 1/6)
        self.assertEqual(p["weights"]["random"]["10"], 1/5)
        self.assertEqual(p["weights"]["random"], p["weights"]["copy"])
        for name in PRIORITIES:
            self.assertNotIn("excluded", p["weights"][name])
            self.assertAlmostEqual(fsum(p["weights"][name].values()), 2)
            self.assertLessEqual(fsum(w * data[i].reservation for i, w in p["weights"][name].items()), 215)

    def test_signal_wins_locally(self):
        data = {str(i): replace(self.h, b="unrelated", reservation=100+i) for i in range(8)}
        data["2"] = self.h
        p = select(data)
        self.assertEqual(p["weights"]["evidence"]["2"], 1)
        self.assertEqual(p["ties"]["evidence"], 1)
        self.assertEqual(p["ties"]["random"], 2)

    def test_zero_budget(self):
        p = select({"x": self.h})
        self.assertEqual(p["queries"], 0)
        self.assertEqual(p["cap_tokens"], 0)
        self.assertEqual(p["weights"]["evidence"]["x"], 0.)

    def test_same_plan_opposite_keys(self):
        panel, records = fake_panel(8)
        observations = records["small"]
        history = {}
        requests = []
        for r in panel:
            uid = r["id"]
            calls = observations[uid]["calls"]
            history[uid] = History(r["question"], r["context"], calls["g_note_a"]["text"],
                                   calls["g_note_b"]["text"], ("gold",)*3, 4,
                                   calls["g_none"]["input_tokens"] + 24)
            requests.extend(calls[l] for l in ("g_note_a", "g_note_b", "g_ab", "g_a", "g_b"))
        plan = select(history)
        results = [evaluate(plan, history, cost(requests), observations, {i: [ref] for i in history})
                   for ref in ("gold", "bad")]
        self.assertEqual(results[0]["methods"]["random"]["found"]["harm"], 2.)
        self.assertEqual(results[1]["methods"]["random"]["found"]["repair"], 2.)
        self.assertEqual(results[1]["methods"]["evidence"]["total_calls"], 42)
        self.assertIsNone(results[1]["methods"]["evidence"]["harm_recall"])
        self.assertFalse(results[0]["evidence_beats_all_by_harm_count"])
        self.assertEqual(select(history), plan)


if __name__ == "__main__":
    unittest.main()
