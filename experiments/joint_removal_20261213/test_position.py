"""Question-grid identity and the supplementary factorial, independent of model files."""
from itertools import product
import unittest

from position import prompt_set
from question_counts import classify
from score_position import analyze
from test_jr import fake_panel, WordTokenizer


class Position(unittest.TestCase):
    def test_question_identity(self):
        for a, b, c, d in product((0, 1), repeat=4):
            kind = classify(a, b, c, d)
            source = (a, b, c, d) in ((1, 1, 0, 0), (0, 0, 1, 1))
            terminal = (a, b, c, d) in ((1, 0, 1, 0), (0, 1, 0, 1))
            self.assertEqual(kind == "same_sources_only", source)
            self.assertEqual(kind == "same_terminal_only", terminal)
            self.assertEqual((a-d)*(b-c), int(source) - int(terminal))

    def test_position_preserves_text(self):
        panel, records = fake_panel(1)
        small, large = [records[k]["0"]["calls"] for k in ("small", "large")]
        prompts = prompt_set(WordTokenizer(), panel[0], small, large["g_ab"])
        raw = prompts["last"][0][1]["content"]
        self.assertLess(raw.index("Evidence note A: alpha recorded"), raw.index("Evidence note B: beta recorded"))
        self.assertLess(raw.index("beta recorded"), raw.index("Question: query"))
        for k in ("mask", "last_mask"):
            self.assertNotIn("alpha", prompts[k][0][1]["content"])
            self.assertNotIn("beta", prompts[k][0][1]["content"])
        self.assertEqual(prompts["last"][1], prompts["last_mask"][1])
        self.assertEqual(prompts["mask"][1], large["g_ab"]["input_tokens"])
        with self.assertRaisesRegex(ValueError, "original prompt"):
            prompt_set(WordTokenizer(), panel[0], small, dict(large["g_ab"], prompt_digest="wrong"))

    def test_all_four_transitions(self):
        panel, records = fake_panel(4)
        observations = {}
        refs = {}
        for i, (before, after) in enumerate(product((0, 1), repeat=2)):
            uid = str(i)
            small = records["small"][uid]["calls"]
            large = records["large"][uid]["calls"]
            refs[uid] = ["gold"]
            source = large["g_ab"]
            def answer(flag):
                return dict(source, text="gold" if flag else "bad")
            observations[uid] = dict(notes=[small["g_note_a"], small["g_note_b"]], direct=answer(before),
                                     ab=answer(after), last=answer(not after), mask=answer(False),
                                     last_mask=answer(True))
        out = analyze(observations, refs)
        self.assertEqual(out["additional_research"]["calls"], 12)
        self.assertEqual(out["position_by_body_em_pp"], -100)
        self.assertEqual(out["transitions"]["last"], dict(original_damage=1, original_gain=1, recovered=1,
                         lost_gain=1, new_damage_from_both_correct=1, new_gain_from_both_wrong=1))
        self.assertEqual(out["paired"]["last_vs_ab"]["corrected"], 2)
        self.assertEqual(out["paired"]["last_vs_ab"]["damaged"], 2)
        self.assertEqual(out["systems"]["last"]["standalone_with_real_note_generation"]["calls"], 12)
        self.assertEqual(out["systems"]["last"]["terminal"]["calls"], 4)


if __name__ == "__main__":
    unittest.main()
