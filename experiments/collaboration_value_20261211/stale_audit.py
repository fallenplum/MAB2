"""Offline diagnostic of transferring exact per-item EM credit across graph edits.

Only the scoring side has the four counterfactual outputs and gold answers.
These are two separate one-edge interventions per item, not a joint edit or a
policy available at service time. Costs and future-question generalization are
outside this outcome-only diagnostic.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from infer import digest, indexed_rows
from panel import PANEL_SIZE, answer_score
from summarize import SERVICE_ROLES


GRAPHS = ("direct", "relay_a", "relay_b", "relay")


def compare(item_em, reverse, keep_tie):
    """item_em has a 00, 10, 01, 11 outcome vector for each question."""
    edges = {}
    affected = set()
    for edge, (only, other) in (("A", (1, 2)), ("B", (2, 1))):
        counts = Counter()
        for uid, y in item_em.items():
            if len(y) != 4 or any(v not in (0, 1) for v in y):
                raise ValueError("Expected four binary EM outcomes per question")
            old = (y[0], y[only])
            new = (y[other], y[3])
            if reverse:
                old, new = new, old
            old_credit = old[1] - old[0]
            keep = old_credit > 0 or (old_credit == 0 and keep_tie)
            achieved = new[int(keep)]
            best = max(new)
            counts["stale_correct"] += achieved
            counts["best_new_background_correct"] += best
            counts["old_credit_ties"] += int(old_credit == 0)
            counts["new_credit_ties"] += int(new[0] == new[1])
            if achieved < best:
                counts["harmful_keep" if keep else "harmful_drop"] += 1
                counts["harm_after_old_tie" if old_credit == 0 else "harm_after_strict_flip"] += 1
                affected.add(uid)
        n = len(item_em)
        losses = counts["harmful_keep"] + counts["harmful_drop"]
        if counts["best_new_background_correct"] - counts["stale_correct"] != losses:
            raise RuntimeError("EM loss does not reconcile with harmful actions")
        edges[edge] = {metric: counts[metric] for metric in (
            "old_credit_ties", "new_credit_ties", "harmful_drop", "harmful_keep",
            "harm_after_old_tie", "harm_after_strict_flip", "stale_correct",
            "best_new_background_correct")}
        edges[edge].update(n=n, lost_correct=losses, loss_em_pp=100 * losses / n)
    return {"edges": edges, "distinct_questions_harmed": len(affected),
            "distinct_questions": len(item_em)}


def load_item_em(root):
    panel = indexed_rows(root / "panel.jsonl")
    keys = indexed_rows(root / "key.jsonl")
    graphs = {name: indexed_rows(root / (name + ".jsonl")) for name in GRAPHS}
    if len(panel) != PANEL_SIZE or panel.keys() != keys.keys():
        raise ValueError("Expected the full frozen panel and paired scoring keys")
    if any(rows.keys() != panel.keys() for rows in graphs.values()):
        raise ValueError("All four graphs must contain all panel IDs")
    codes = set()
    item_em = {}
    for uid, blind in panel.items():
        evaluations = []
        for name, rows in graphs.items():
            record = rows[uid]
            if (record["model"] != "Qwen2.5-0.5B-Instruct" or record["quantization"] != "none"
                    or record["input_digest"] != digest(blind) or record["strategy"] != name):
                raise ValueError("Mismatched frozen input, model, precision or graph")
            codes.add(record["inference_code"])
            roles = [c["role"] for c in record["reused_note_calls"] + record["calls"]]
            if roles != SERVICE_ROLES[name]:
                raise ValueError("Unexpected role sequence")
            if name in ("relay_a", "relay_b"):
                role = name[-1]
                full_note = [c for c in graphs["relay"][uid]["calls"] if c["role"] == role]
                if len(full_note) != 1 or full_note != record["reused_note_calls"]:
                    raise ValueError("Single-note graph did not reuse the corresponding original note")
            evaluations.append(answer_score(record["prediction"], keys[uid]["answer"])[0])
        item_em[uid] = tuple(evaluations)
    if len(codes) != 1:
        raise ValueError("Incompatible inference versions")
    return item_em


def self_test():
    cases = {"and": (0, 0, 0, 1), "xor": (0, 1, 1, 0), "xnor": (1, 0, 0, 1),
             "only_a": (0, 1, 0, 1), "or": (0, 1, 1, 1), "flat": (0, 0, 0, 0)}
    for reverse, keep_tie, drops, keeps, distinct in (
        (False, False, 2, 1, 3), (False, True, 1, 1, 2),
        (True, False, 2, 1, 3), (True, True, 1, 1, 2),
    ):
        result = compare(cases, reverse, keep_tie)
        for edge in result["edges"].values():
            if (edge["harmful_drop"], edge["harmful_keep"], edge["lost_correct"]) != (drops, keeps, drops + keeps):
                raise RuntimeError("Hand-labeled flips and ties disagree with the diagnostic")
        if result["distinct_questions_harmed"] != distinct:
            raise RuntimeError("Questions harmed by both edges must be counted once")
    # The asymmetry matters: the old tie for A and new tie for B behave differently.
    asymmetric = compare({"case": (1, 1, 0, 1)}, reverse=False, keep_tie=False)
    if (asymmetric["edges"]["A"]["harmful_drop"], asymmetric["edges"]["B"]["lost_correct"]) != (1, 0):
        raise RuntimeError("Swapped edge labels or backgrounds")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    if args.self_test:
        self_test()
        print("Hand-labeled synthetic checks passed.")
        return
    if args.private is None or args.out is None:
        cli.error("--private and --out are required for complete-panel scoring")
    values = load_item_em(args.private)
    result = {"scope": "Offline descriptive EM loss from reusing an exactly known prior "
                       "per-question credit. The best action uses labeled counterfactuals. "
                       "No deployable policy, expected future loss or revalidation-cost benefit is measured.",
              "edits": {}}
    for direction, reverse in (("other_off_to_on", False), ("other_on_to_off_sensitivity", True)):
        result["edits"][direction] = {
            ("keep_on_tie" if keep_tie else "drop_on_tie"): compare(values, reverse, keep_tie)
            for keep_tie in (False, True)}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
