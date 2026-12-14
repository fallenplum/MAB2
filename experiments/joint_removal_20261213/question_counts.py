"""Exploratory JR1 question-level decomposition after the primary readout."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from audit import save
from checks import require
from metrics import event, graphs
from position import inputs
from worker import TASKS, READERS, indexed_rows


def classify(a, b, c, d):
    """Row = source draw, column = terminal draw. Four binary harmful-event flags."""
    horizontal = 2 * (a*b + c*d)
    vertical = 2 * (a*c + b*d)
    require(horizontal - vertical == 2 * (a-d) * (b-c), "bad orientation")
    if horizontal > vertical:
        return "same_sources_only"
    if horizontal < vertical:
        return "same_terminal_only"
    return ("zero", "one", "two_diagonal", "three", "four")[a+b+c+d]


def breakdown(root, task, summary):
    _, small, large = inputs(root, task)
    refs = {i: v["references"] for i, v in indexed_rows(root / task / "keys.jsonl").items()}
    require(small.keys() == large.keys() == refs.keys(), "missing question")
    categories = Counter()
    cap_groups = {}
    roles = Counter()
    identical_pairs = 0
    for uid, ref in refs.items():
        calls = small[uid]["calls"]
        harmful = [int(event(graphs(calls, s, t), ref)["broken"]) for s, t in product(range(2), repeat=2)]
        categories[classify(*harmful)] += 1
        identical_pairs += int(all(calls["s0_note_"+k]["text"] == calls["s1_note_"+k]["text"] for k in "ab"))
        for r in calls.values():
            if r["reached_token_limit"]:
                roles["small_" + r["role"]] += 1
        roles["large_answer"] += sum(r["reached_token_limit"] for r in large[uid]["calls"].values())
        n_cap = sum(calls["g_note_" + k]["reached_token_limit"] for k in "ab")
        group = cap_groups.setdefault(str(n_cap), Counter())
        group["questions"] += 1
        for reader, r in (("small", small[uid]), ("large", large[uid])):
            e = event(graphs(r["calls"]), ref)
            group[reader + "_broken"] += int(e["broken"])
            group[reader + "_repaired"] += int(e["repaired"])
            group[reader + "_ab_correct"] += int(e["full_correct"])
            group[reader + "_none_correct"] += int(e["joint_correct"])
    re = summary["recurrence"]
    require(len(refs) - categories["zero"] == re["distinct_harmed_questions"], "question total")
    h, v = categories["same_sources_only"], categories["same_terminal_only"]
    require(2 * (h - v) == re["new_terminal_harm"] - re["new_source_harm"], "directional difference")
    require(sum(roles.values()) == sum(summary["actual_research"][r]["limit_reached"] for r in READERS),
            "limit total")
    return dict(harm_patterns={k: categories[k] for k in ("zero", "one", "two_diagonal",
                     "same_sources_only", "same_terminal_only", "three", "four")},
                directional_questions=h+v, net_question_difference=h-v,
                unchanged_upstream_text_pairs=identical_pairs,
                by_greedy_notes_hitting_limit=cap_groups, calls_hitting_limit_by_role=roles)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    results = {t: breakdown(args.root, t, json.loads((args.out / (t+".json")).read_bytes())) for t in TASKS}
    save(args.out / "question_counts.json", dict(exploratory=True, tasks=results))
    print(json.dumps(results))
