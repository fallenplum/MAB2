"""CPU-only contract tests. Synthetic strings here never enter measured panels."""
import copy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from checks import check_batch, process_ledger, verify_panel_receipt
from prepare import materialize
from metrics import event, grade, paired, recurrence
from score import analyze, study_summary
from worker import CAP, MODELS, READERS, code_id, digest, run_batch


class WordTokenizer:
    def apply_chat_template(self, chat, tokenize, add_generation_prompt):
        return " ".join(m["content"] for m in chat).split()


class Stub:
    tokenizer = WordTokenizer()

    def generate(self, requests, role, batch_key, seed=None):
        inputs = [self.tokenizer.apply_chat_template(chat, True, True) for chat in requests]
        width = max(map(len, inputs))
        n = len(inputs)
        result = []
        for words in inputs:
            if role == "answer":
                value = "gold" if "alpha" in words or "beta" in words else "bad"
            else:
                value = "alpha recorded" if role == "a" else "beta recorded"
            result.append(dict(text=value, role=role, input_tokens=len(words), output_tokens=len(value.split()),
                               batch_id=batch_key, batch_size=n, batch_generation_seconds=.5,
                               allocated_generation_seconds=.5 / n, batch_service_seconds=1.,
                               allocated_service_seconds=1. / n, sample_seed=seed,
                               padded_context_width=width, reached_token_limit=False))
        return result


def fake_panel(n):
    panel = [dict(id=str(i), question="query " * (i % 3 + 1), context="context") for i in range(n)]
    records = {}
    for reader in READERS:
        parents = records.get("small")
        rows = run_batch(Stub(), "hotpot", reader, panel, parents)
        batch = dict(rows=rows, panel=digest(panel), source=digest(list(parents.values())) if parents else None)
        check_batch("hotpot", reader, panel, batch, parents, Stub.tokenizer)
        records[reader] = {r["id"]: r for r in rows}
    return panel, records


def grid(n, is_broken):
    blocks = {}
    for s, t in product(range(2), repeat=2):
        blocks[s, t] = {uid: event(["gold" if is_broken(s, t) else "bad"] * 3 + ["bad"], ["gold"])
                        for uid in range(n)}
    return blocks


class JR1(unittest.TestCase):
    def test_real_preparer_receipt_roundtrip(self):
        rows = [dict(_id="stub", question="City of origin?", context=[["Notes", ["Café."]]], answer="Paris")]
        with TemporaryDirectory() as tmp:
            receipt = materialize("hotpot", rows, None, Path(tmp))
            path = Path(tmp) / "panel.jsonl"
            verify_panel_receipt(path, receipt["blind_digest"])
            path.write_bytes(path.read_bytes().replace(b"origin", b"birth"))
            with self.assertRaisesRegex(ValueError, "prepared panel differs"):
                verify_panel_receipt(path, receipt["blind_digest"])

    def test_event_truth_table(self):
        for truth in product((0, 1), repeat=4):
            values = ["gold" if x else "bad" for x in truth]
            out = event(values, ["gold"])
            self.assertEqual(out["broken"], truth == (1, 1, 1, 0))
            self.assertEqual(out["repaired"], truth == (0, 0, 0, 1))
            self.assertEqual(out["sign_reversal"], truth in ((1, 0, 0, 1), (0, 1, 1, 0)))

    def test_alias_not_agreement(self):
        a = event(["usa", "USA", "America", "no"], ["USA", "America"])
        self.assertTrue(a["em_only_broken"])
        self.assertFalse(a["agree"])
        self.assertFalse(a["broken"])
        self.assertTrue(event([" yes ", "yes", "yes", "no"], ["yes"])["broken"])
        self.assertEqual(grade("  ", ["the"]), (0, 0.0))
        self.assertEqual(grade("yes", ["yes or no"]), (0, 0.0))
        self.assertEqual(grade("book", ["story", "book"]), (1, 1.0))
        self.assertAlmostEqual(grade("blue", ["color", "blue bird"])[1], 2 / 3)

    def test_changes_hidden_by_mean(self):
        x = {0: (1, 1), 1: (0, 0)}
        y = {0: (0, 0), 1: (1, 1)}
        p = paired(x, y)
        self.assertEqual((p["corrected"], p["damaged"], p["delta_em_pp"]), (1, 1, 0))
        with self.assertRaises(ValueError):
            paired(x, {0: (0, 0)})

    def test_recurrence_orientation(self):
        same_upstream = recurrence(grid(10, lambda s, t: s == 0), set(range(10)))
        self.assertEqual(same_upstream["direction"], "direction_supported")
        self.assertEqual((same_upstream["starts"], same_upstream["new_terminal_harm"],
                          same_upstream["new_source_harm"]), (20, 20, 0))
        self.assertEqual(same_upstream["both_wrong_new_terminal_harm"], 20)
        same_terminal = recurrence(grid(10, lambda s, t: t == 0), set(range(10)))
        self.assertEqual(same_terminal["direction"], "direction_failed")
        self.assertEqual(same_terminal["unchanged_graph_new_seed_wrong"], 20)
        sparse = recurrence(grid(9, lambda s, t: True), set(range(9)))
        self.assertEqual(sparse["starts"], 36)
        self.assertEqual(sparse["direction"], "inconclusive_sparse")

    def test_shared_direct_restriction(self):
        blocks = grid(10, lambda s, t: t == 0)
        for s in range(2):
            for uid in range(10):
                blocks[s, 1][uid] = event(["gold"] * 4, ["gold"])
        r = recurrence(blocks, set(range(10)))
        self.assertEqual((r["both_no_note_wrong_starts"], r["new_source_harm"]), (0, 20))
        blocks[0, 0][0]["joint_correct"] = True
        with self.assertRaisesRegex(ValueError, "no-note"):
            recurrence(blocks, set(range(10)))

    def test_real_worker_layout_and_charges(self):
        panel, records = fake_panel(5)
        out = analyze(records, {r["id"]: ["gold"] for r in panel})
        self.assertEqual(out["actual_research"]["small"]["calls"], 145)
        self.assertEqual(out["actual_research"]["large"]["calls"], 20)
        self.assertEqual(out["actual_research"]["small"]["service_seconds"], 29)
        self.assertEqual(out["systems"]["large_ab"]["cost"]["calls"], 15)
        self.assertEqual(out["systems"]["large_b"]["cost"]["calls"], 10)
        self.assertEqual(out["systems"]["small_none"]["cost"]["calls"], 5)
        self.assertEqual(out["systems"]["vote3"]["cost"]["calls"], 15)
        self.assertEqual(out["paired"]["small_ab_vs_vote3"]["corrected"], 5)
        self.assertEqual(out["controls"]["broken_both"], 5)
        self.assertTrue(out["greedy"]["small"]["support_screen"])
        self.assertEqual(out["greedy"]["large"]["distinct_nonempty"]["broken"], 5)
        self.assertEqual(out["recurrence"]["distinct_harmed_questions"], 5)

    def test_batch_rejects_tampering(self):
        panel, records = fake_panel(2)
        for label, field, new in (("s1_t0_ab", "sample_seed", None),
                                  ("g_ab", "prompt_digest", "other"),
                                  ("mask_ab", "input_tokens", 1),
                                  ("g_b", "allocated_service_seconds", 3)):
            rows = copy.deepcopy(list(records["small"].values()))
            rows[0]["calls"][label][field] = new
            batch = dict(rows=rows, panel=digest(panel), source=None)
            with self.assertRaises(ValueError):
                check_batch("hotpot", "small", panel, batch, None, Stub.tokenizer)
        batch = dict(rows=list(records["large"].values()), panel=digest(panel), source=None)
        with self.assertRaisesRegex(ValueError, "parent"):
            check_batch("hotpot", "large", panel, batch, records["small"], Stub.tokenizer)

    def test_complete_panel_and_conjunctive_screen(self):
        panel, records = fake_panel(256)
        weak = analyze(records, {r["id"]: ["gold" if i < 4 else "bad"] for i, r in enumerate(panel)})
        strong = analyze(records, {r["id"]: ["gold"] for r in panel})
        study = study_summary({"hotpot": weak, "2wiki": strong}, {"process_seconds": 100.})
        self.assertEqual(study["screens"]["small_greedy"], "failed_support_screen")
        self.assertEqual(study["actual_research"]["calls"], 16896)
        with self.assertRaisesRegex(ValueError, "missing task"):
            study_summary({"hotpot": weak}, {})
        with self.assertRaisesRegex(ValueError, "keys"):
            analyze(records, {"0": ["gold"]})

    def test_retry_charged_and_interrupted_rejected(self):
        history = {"cap": CAP, "attempts": [
            dict(reader=r, model=MODELS[r], code=code_id(), status=status, elapsed_seconds=10.,
                 returncode=0 if status == "complete" else 1)
            for r, status in (("small", "failed"), ("small", "complete"), ("large", "complete"))]}
        self.assertEqual(process_ledger(history)["process_seconds"], 30)
        history["attempts"][0]["elapsed_seconds"] = CAP
        with self.assertRaisesRegex(ValueError, "cap exceeded"):
            process_ledger(history)
        history["attempts"].pop()
        with self.assertRaisesRegex(ValueError, "inference incomplete"):
            process_ledger(history)


if __name__ == "__main__":
    unittest.main()
