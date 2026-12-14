"""JR1-A. Select from a restricted history, then measure exposures and costs offline."""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
import json
from math import fsum
from pathlib import Path
import re

from checks import process_ledger, require
from metrics import event, graphs
from score import cost
from worker import (ANSWER, MODELS, READERS, TASKS, SIZES, indexed_rows, messages,
                    read_panel, read_traces, write_atomic)
from infer import ANSWER_CAP


PRIORITIES = ("evidence", "random", "cheapest", "length", "overlap", "copy")


@dataclass(frozen=True)
class History:
    question: str
    context: str
    a: str
    b: str
    answers: tuple
    length: int
    reservation: int


def words(text):
    return re.findall("[a-z0-9]+", text.lower())


def evidence(text):
    return {w for w in words(text) if len(w) >= 4 or any(c.isdigit() for c in w)}


def similarity(a, b):
    return Fraction(len(a & b), len(a | b) or 1)


def contains(values, sequence):
    return bool(sequence) and any(values[i:i + len(sequence)] == sequence for i in range(len(values)))


def priorities(h):
    require(len(h.answers) == 3 and len(set(h.answers)) == 1, "ineligible history")
    allowed = evidence(h.context) - evidence(h.question) - evidence(h.answers[0])
    a, b = words(h.a), words(h.b)
    answer = words(h.answers[0])
    return dict(evidence=similarity(evidence(h.a) & allowed, evidence(h.b) & allowed),
                random=0, cheapest=-h.reservation, length=h.length, overlap=similarity(set(a), set(b)),
                copy=int(contains(a, answer) and contains(b, answer)))


def select(history):
    """Input has no direct prediction, gold, status or outcomes from the other reader."""
    require(all(type(h) is History and len(h.answers) == 3 for h in history.values()), "invalid history")
    scores = {uid: priorities(h) for uid, h in history.items() if len(set(h.answers)) == 1}
    order = sorted(scores, key=lambda i: (history[i].reservation, i))
    k = len(order) // 4
    size, extra = divmod(len(order), k) if k else (0, 0)
    weights = {m: {i: 0.0 for i in order} for m in PRIORITIES}
    ties = Counter()
    cap = start = 0
    for b in range(k):
        end = start + size + int(b < extra)
        group = order[start:end]
        cap += max(history[i].reservation for i in group)
        start = end
        for m in PRIORITIES:
            best = max(scores[i][m] for i in group)
            choices = [i for i in group if scores[i][m] == best]
            ties[m] += int(len(choices) > 1)
            for uid in choices:
                weights[m][uid] = 1 / len(choices)
    require((not k or start == len(order)) and all(abs(fsum(w.values()) - k) < 1e-9
            for w in weights.values()), "budget allocation error")
    return dict(eligible=len(order), queries=k, cap_tokens=cap, ties=dict(ties), weights=weights)


def project_history(root, task, reader, panel, tokenizer):
    """Project the joint batch files onto exactly five recorded calls per question."""
    notes, triples = {}, {}
    for owner, labels, target in (("small", ("g_note_a", "g_note_b"), notes),
                                  (reader, ("g_ab", "g_a", "g_b"), triples)):
        for start in range(0, len(panel), SIZES[owner]):
            path = root / task / owner / f"{start:04d}.json"
            for row in json.loads(path.read_bytes())["rows"]:
                target[row["id"]] = tuple(row["calls"][label] for label in labels)
    require(set(notes) == set(triples) == {r["id"] for r in panel}, "incomplete history")
    data = {}
    for row in panel:
        uid = row["id"]
        a, b = notes[uid]
        prompt = messages(row, ANSWER)
        price = len(tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)) + ANSWER_CAP
        data[uid] = History(row["question"], row["context"], a["text"], b["text"],
                            tuple(r["text"].strip() for r in triples[uid]),
                            a["output_tokens"] + b["output_tokens"], price)
    common = cost(chain.from_iterable(chain(notes.values(), triples.values())))
    require(common["calls"] == len(panel) * 5, "missing history charges")
    return data, common


def evaluate(plan, history, common, records, refs):
    require(records.keys() == history.keys() == refs.keys(), "mismatched audit records")
    events, direct = {}, {}
    for i, h in history.items():
        calls = records[i]["calls"]
        full = graphs(calls)
        require(h.answers == tuple(x.strip() for x in full[:3]), "history answer changed")
        require(h.reservation == calls["g_none"]["input_tokens"] + ANSWER_CAP, "reservation mismatch")
        if len(set(h.answers)) == 1:
            e = event(full, refs[i])
            direct[i] = calls["g_none"]
            events[i] = dict(harm=e["broken"], repair=e["repaired"],
                             change=full[0].strip() != full[3].strip())
    require(len(events) == plan["eligible"], "eligible group changed")
    targets = {k: sum(int(e[k]) for e in events.values()) for k in ("harm", "repair", "change")}
    methods = {}
    for m, weights in plan["weights"].items():
        require(weights.keys() == events.keys(), "eligibility mismatch")
        found = {k: fsum(w * events[i][k] for i, w in weights.items()) for k in targets}
        bill = {k: fsum(w * direct[i][k] for i, w in weights.items())
                for k in ("input_tokens", "output_tokens", "allocated_service_seconds")}
        inc = bill["input_tokens"] + bill["output_tokens"]
        require(inc <= plan["cap_tokens"] + 1e-8, "actual tokens over shared cap")
        methods[m] = dict(found=found, harm_recall=found["harm"] / targets["harm"] if targets["harm"] else None,
                          harms_per_1k_incremental_tokens=1000 * found["harm"] / inc if inc else None,
                          tied_blocks=plan["ties"].get(m, 0), expected_incremental=bill,
                          expected_total_tokens=inc + common["total_tokens"],
                          total_calls=common["calls"] + plan["queries"],
                          expected_total_service_seconds=common["service_seconds"] + bill["allocated_service_seconds"])
    advantage = all(methods["evidence"]["found"]["harm"] > methods[m]["found"]["harm"] + 1e-10
                    for m in PRIORITIES if m != "evidence")
    return dict(n=len(history), common_history=common, eligible=len(events), all_eligible=targets,
                queries=plan["queries"], incremental_cap_tokens=plan["cap_tokens"],
                evidence_beats_all_by_harm_count=advantage, methods=methods)


def save(path, data):
    value = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        require(path.read_text(encoding="utf-8") == value, "different existing result")
    else:
        write_atomic(path, value)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    process_ledger(json.loads((args.root / "execution.json").read_bytes()))
    require((args.out / "summary.json").is_file(), "complete JR1 checks and scoring first")
    from transformers import AutoTokenizer
    panels = {t: read_panel(args.root / t) for t in TASKS}
    all_history, plans = {}, {}
    for reader in READERS:
        tok = AutoTokenizer.from_pretrained(args.models / MODELS[reader], local_files_only=True, padding_side="left")
        plans[reader] = {}
        for task in TASKS:
            h, common = project_history(args.root, task, reader, panels[task], tok)
            all_history[task, reader] = (h, common)
            plans[reader][task] = select(h)
    save(args.root / "audit_plan.json", plans)
    print("Fixed the audit priorities for all tasks and readers.", flush=True)
    results = {}
    for task in TASKS:
        refs = {i: r["references"] for i, r in indexed_rows(args.root / task / "keys.jsonl").items()}
        parent = json.loads((args.out / (task + ".json")).read_bytes())
        results[task] = {}
        for reader in READERS:
            records = read_traces(args.root, task, reader, panels[task])
            result = evaluate(plans[reader][task], *all_history[task, reader], records, refs)
            require(result["all_eligible"]["harm"] == parent["greedy"][reader]["broken"] and
                    result["all_eligible"]["repair"] == parent["greedy"][reader]["repaired"] and
                    result["eligible"] == parent["greedy"][reader]["agree"], "JR1 mismatch")
            results[task][reader] = result
    passed = all(results[t]["small"]["all_eligible"]["harm"] >= 5 and
                 results[t]["small"]["evidence_beats_all_by_harm_count"] for t in TASKS)
    save(args.out / "audit.json", dict(study="JR1-A", development_only=True,
                                      evidence_screen=passed, results=results))
    print("Evidence-priority screen", passed)


if __name__ == "__main__":
    main()
