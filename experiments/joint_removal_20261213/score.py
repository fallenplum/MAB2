"""Score the entire completed JR1 rectangle. Emit aggregate counts only."""
import argparse
from itertools import product
import json
from math import fsum
from pathlib import Path

from checks import checked_study, require
from metrics import event, grade, graphs, greedy_stats, paired, recurrence, summarize_events
from worker import TASKS, READERS, MASKS, indexed_rows, write_atomic
from infer import vote
from panel import normalize


def cost(calls):
    rows = list(calls)
    tokens_in = sum(r["input_tokens"] for r in rows)
    tokens_out = sum(r["output_tokens"] for r in rows)
    return dict(calls=len(rows), input_tokens=tokens_in, output_tokens=tokens_out,
                total_tokens=tokens_in + tokens_out,
                generation_seconds=fsum(r["allocated_generation_seconds"] for r in rows),
                service_seconds=fsum(r["allocated_service_seconds"] for r in rows),
                limit_reached=sum(r["reached_token_limit"] for r in rows),
                empty_outputs=sum(not r["text"].strip() for r in rows))


def evaluate(records, parents, refs, source, terminal, mask, vote3=False):
    """Charge the real source requests a standalone run of this system would need."""
    scores, charged = {}, []
    for uid, ref in refs.items():
        calls = records[uid]["calls"]
        if vote3:
            requests = [calls[f"t{t}_none"] for t in range(3)]
            charged.extend(requests)
            answer = vote([r["text"] for r in requests])
        else:
            charged.extend(parents[uid]["calls"][source + "_note_" + role] for role in mask)
            last = calls[terminal]
            charged.append(last)
            answer = last["text"]
        scores[uid] = grade(answer, ref)
    n = len(scores)
    bill = cost(charged)
    require(bill["calls"] == n * (3 if vote3 else 1 + len(mask)), "incomplete system costs")
    correct = sum(x for x, _ in scores.values())
    result = dict(n=n, correct=correct, em_pct=100 * correct / n,
                  f1_pct=100 * fsum(f for _, f in scores.values()) / n,
                  tokens_per_question=bill["total_tokens"] / n, cost=bill)
    return result, scores


def systems(records, refs):
    small = records["small"]
    table, scores = {}, {}

    def add(name, reader, label, mask, vote3=False):
        table[name], scores[name] = evaluate(records[reader], small, refs, "g", label, mask, vote3)

    for reader in READERS:
        for mask in MASKS:
            name = mask or "none"
            add(f"{reader}_{name}", reader, "g_" + name, mask)
    add("vote3", "small", None, "", True)
    add("small_ba", "small", "g_ba", "ba")
    for mask in ("a", "b", "ab"):
        add("mask_" + mask, "small", "mask_" + mask, "ab")
    pairs = {}
    for reader in READERS:
        for mask in ("ab", "a", "b"):
            pairs[f"{reader}_{mask}_vs_none"] = paired(scores[f"{reader}_{mask}"], scores[f"{reader}_none"])
    for candidate, baseline in (("vote3", "small_none"), ("small_ab", "vote3"),
                                ("large_none", "small_none"), ("large_ab", "small_ab"),
                                ("small_ab", "large_none"), ("small_ba", "small_ab"),
                                ("mask_a", "small_ab"), ("mask_b", "small_ab"), ("mask_ab", "small_ab")):
        pairs[candidate + "_vs_" + baseline] = paired(scores[candidate], scores[baseline])
    return table, pairs


def controls(small, refs, greedy):
    masked = {}
    swapped = 0
    for uid, obs in small.items():
        calls = obs["calls"]
        swapped += int(calls["g_ab"]["text"].strip() != calls["g_ba"]["text"].strip())
        masked[uid] = event([calls[label]["text"] for label in ("g_ab", "mask_b", "mask_a", "mask_ab")],
                            refs[uid])
    return dict(masked=summarize_events(masked), swapped_answer_changed=swapped,
                broken_both=sum(greedy[i]["broken"] and masked[i]["broken"] for i in refs),
                repaired_both=sum(greedy[i]["repaired"] and masked[i]["repaired"] for i in refs))


def grid(small, refs):
    cells, table = {}, {}
    for s, t in product(range(2), repeat=2):
        cells[s, t] = {i: event(graphs(r["calls"], s, t), refs[i]) for i, r in small.items()}
        key = f"s{s}_t{t}"
        entry = {}
        for mask in MASKS:
            label = key + "_" + mask if mask else f"t{t}_none"
            result, score = evaluate(small, small, refs, f"s{s}", label, mask)
            entry[mask or "none"] = result
            if not mask:
                direct = score
            elif mask == "ab":
                both = score
        entry["ab_vs_none"] = paired(both, direct)
        table[key] = entry
    return recurrence(cells, set(refs)), table


def breakdown(refs, outcomes):
    """Descriptive sensitivity, never part of the support screens."""
    answer_type = {i: normalize(r[0]) in {"yes", "no"} for i, r in refs.items()}
    result = {}
    for label, yn in (("yes_no", True), ("other", False)):
        subset = {i: e for i, e in outcomes.items() if answer_type[i] == yn}
        result[label] = summarize_events(subset) if subset else {"n": 0}
    return result


def analyze(records, refs):
    require(all(rows.keys() == refs.keys() for rows in records.values()), "keys and observations differ")
    require(all(values and all(isinstance(v, str) and v.strip() for v in values)
                for values in refs.values()), "missing reference")
    summary, events, bills, sensitivity = {}, {}, {}, {}
    for reader in READERS:
        summary[reader], events[reader] = greedy_stats(records[reader], refs, records["small"])
        sensitivity[reader] = breakdown(refs, events[reader])
        bills[reader] = cost(c for row in records[reader].values() for c in row["calls"].values())
        require(bills[reader]["calls"] == len(refs) * (29 if reader == "small" else 4),
                "incomplete research ledger")
    controls_summary = controls(records["small"], refs, events["small"])
    systems_table, paired_table = systems(records, refs)
    repeat, seeds = grid(records["small"], refs)
    overlap = sum(events["small"][i]["broken"] and events["large"][i]["broken"] for i in refs)
    return dict(greedy=summary, controls=controls_summary, recurrence=repeat,
                exploratory=dict(answer_type=sensitivity, both_reader_harm=overlap),
                systems=systems_table, paired=paired_table, sampled_systems=seeds, actual_research=bills)


def study_summary(by_task, ledger):
    require(set(by_task) == set(TASKS), "missing task")
    joint = {}
    for reader in READERS:
        support = all(by_task[t]["greedy"][reader]["support_screen"] for t in TASKS)
        joint[reader + "_greedy"] = "supported" if support else "failed_support_screen"
    status = [by_task[t]["recurrence"]["direction"] for t in TASKS]
    joint["sampling"] = ("direction_failed" if "direction_failed" in status else
                         "inconclusive_sparse" if "inconclusive_sparse" in status else "direction_supported")
    bills = [r for task in by_task.values() for r in task["actual_research"].values()]
    total = {key: sum(r[key] for r in bills) for key in bills[0]}
    require(total["calls"] == 512 * 33, "wrong study size")
    require(total["service_seconds"] <= ledger["process_seconds"], "impossible process time")
    return dict(study="JR1", development_only=True, screens=joint, actual_research=total, **ledger)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    records, ledger = checked_study(args.root, args.models)
    print("Verified blind panels, graph inputs, seeds and costs on both tasks", flush=True)
    by_task = {}
    for task in TASKS:
        keys = indexed_rows(args.root / task / "keys.jsonl")
        refs = {i: k["references"] for i, k in keys.items()}
        by_task[task] = analyze(records[task], refs)
    summary = study_summary(by_task, ledger)
    for name, content in {**by_task, "summary": summary}.items():
        path = args.out / (name + ".json")
        data = json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != data:
            raise ValueError("refusing to overwrite another result")
        if not path.exists():
            write_atomic(path, data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
