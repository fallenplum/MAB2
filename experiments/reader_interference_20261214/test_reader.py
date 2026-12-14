"""CPU tests for the precommitted JR2 controls, accounting and signs."""
import unittest

from runner import (CELLS, READERS, chat_set, exchange, record)
from measure import check_call, contrasts, gap_summary, screens, summarize, titles
from test_jr import Stub


def pool():
    return {str(i): {k: dict(text=f"word {k}{i}", output_tokens=t)
                     for k, t in zip("ab", lens)}
            for i, lens in enumerate([(5, 2), (2, 2), (2, 5), (8, 2)])}


def grades(large, small):
    return {reader: {k: {i: (int(i < n), float(i < n)) for i in range(4)}
                     for k, n in zip(CELLS, counts)}
            for reader, counts in (("large", large), ("small", small))}


class Tests(unittest.TestCase):
    def test_donor_exchange_and_ties(self):
        notes = pool()
        e = exchange(notes)
        self.assertEqual(e, {"1":"2", "2":"1", "0":"3", "3":"0"})
        self.assertTrue(all(i != e[i] and e[e[i]] == i for i in notes))
        self.assertEqual(exchange(dict(reversed(list(notes.items())))), e)
        self.assertEqual(set(e), set(e.values()))
        with self.assertRaises(ValueError):
            exchange({"one": notes["0"]})

    def test_only_bodies_change(self):
        row = dict(question="What?", id="0", context="[Book] first\n\n[Author] second")
        chats = chat_set(Stub.tokenizer, row, pool(), "3")
        self.assertEqual(titles(row), {"book", "author"})
        self.assertEqual(set(chats), set(CELLS))
        self.assertNotIn("Evidence note", chats["D"][1]["content"])
        for k in ("R","M","U"):
            self.assertTrue(chats[k][1]["content"].startswith(chats["D"][1]["content"]))
        self.assertIn("word a3", chats["U"][1]["content"])
        self.assertIn("word b3", chats["U"][1]["content"])
        self.assertNotIn("a0", chats["U"][1]["content"])
        self.assertNotIn("word", chats["M"][1]["content"])
        self.assertEqual(len(chats["M"][1]["content"].split()),len(chats["R"][1]["content"].split()))

    def test_signs_and_no_pooling(self):
        good = contrasts(grades((4,1,3,2),(3,2,3,1)), list(range(4)))
        tie = contrasts(grades((3,2,2,1),(3,2,3,2)), list(range(4)))
        self.assertEqual(good["large_minus_small_R_D_pp"], -50.)
        self.assertEqual(good["both_readers_harmed"], 1)
        self.assertEqual(good["large"]["paired"]["R-U"]["delta_em_pp"], -25.)
        self.assertEqual(good["large"]["paired"]["U-M"]["delta_em_pp"], -25.)
        self.assertEqual(good["large"]["paired"]["M-D"]["delta_em_pp"], -25.)
        groups = {t:dict(overall=good) for t in ("hotpot","2wiki")}
        self.assertTrue(all(screens(groups).values()))
        groups["2wiki"] = dict(overall=tie)
        self.assertFalse(any(screens(groups).values()))
        with self.assertRaisesRegex(ValueError, "missing tasks"):
            screens({"hotpot": groups["hotpot"]})

    def test_actual_and_standalone_calls(self):
        engine = Stub()
        rows = [dict(id=str(i), question="which", context="given") for i in range(16)]
        notes = {r["id"]: {} for r in rows}
        for role in "ab":
            record(engine, "hotpot", "small", rows, role, role,
                   [[dict(content="note")] for r in rows], notes)
        d = exchange(notes)
        data = {}
        for reader in READERS:
            size = 16 if reader == "small" else 8
            out = {r["id"]: {} for r in rows}
            for start in range(0, 16, size):
                block = rows[start:start+size]
                for k in CELLS:
                    chats = [chat_set(engine.tokenizer, q, notes, d[q["id"]])[k] for q in block]
                    record(engine, "hotpot", reader, block, k, "answer", chats, out)
                    obs = out[block[0]["id"]][k]
                    check_call(obs, "hotpot", reader, block, k, "answer", chats[0])
                    with self.assertRaisesRegex(ValueError, "different request"):
                        check_call(obs, "hotpot", reader, block, k, "answer", [])
            data[reader] = out
        s = summarize((notes, data, {}), {i:["gold"] for i in notes})
        self.assertEqual(s["actual"]["calls"], 160)
        self.assertEqual(s["actual"]["service_seconds"], 14.)
        self.assertEqual(s["costs"]["large"]["U"]["standalone"]["calls"], 48)
        self.assertEqual(s["costs"]["small"]["D"]["standalone"]["calls"], 16)
        self.assertEqual(s["overall"]["large"]["paired"]["R-M"]["corrected"], 16)
        self.assertEqual(s["exploratory_both_direct_correct"]["n"], 0)
        with self.assertRaisesRegex(ValueError, "references"):
            summarize((notes, data, {}), {"0":["gold"]})

    def test_marginal_lengths_vs_individual(self):
        self.assertEqual(gap_summary([2, -2, 0, 0]), dict(n=4, identical_length=2, signed_total=0,
                         mean_absolute=1., max_absolute=2))


if __name__ == "__main__":
    unittest.main()
