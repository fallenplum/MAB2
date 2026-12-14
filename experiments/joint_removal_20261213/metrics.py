"""Question-paired measurements for the four observed graph outcomes."""
from collections import Counter
from itertools import product
from statistics import mean

from worker import MASKS
from panel import answer_score


def grade(text, refs):
    if not text.strip():
        return 0, 0.0
    scores = [answer_score(text, ref) for ref in refs]
    return max(e for e, _ in scores), max(f for _, f in scores)


def event(texts, refs):
    """Order is AB, A only, B only, neither. Equality uses text, not EM."""
    full, only_a, only_b, empty = [value.strip() for value in texts]
    y11, y10, y01, y00 = [grade(value, refs)[0] for value in texts]
    agree = full == only_a == only_b
    em_tie = y11 == y10 == y01
    interaction = y11 - y10 - y01 + y00
    return dict(agree=agree, agree_correct=agree and bool(y11), agree_wrong=agree and not y11,
                broken=agree and y11 > y00, repaired=agree and y11 < y00,
                unchanged_em=em_tie, em_only_broken=em_tie and y11 > y00,
                em_only_repaired=em_tie and y11 < y00,
                nonadditive=bool(interaction), sign_reversal=abs(interaction) == 2,
                full_correct=bool(y11), joint_correct=bool(y00))


def summarize_events(events):
    fields = next(iter(events.values())).keys()
    counts = {field: sum(int(e[field]) for e in events.values()) for field in fields}
    if counts["agree_correct"] + counts["agree_wrong"] != counts["agree"]:
        raise ValueError("unreconciled agreement counts")
    return {"n": len(events), **counts}


def paired(candidate, baseline):
    if not candidate or candidate.keys() != baseline.keys():
        raise ValueError("mismatched system coverage")
    corrected = sum(candidate[i][0] > baseline[i][0] for i in candidate)
    damaged = sum(candidate[i][0] < baseline[i][0] for i in candidate)
    return {"n": len(candidate), "corrected": corrected, "damaged": damaged,
            "delta_em_pp": 100 * (corrected - damaged) / len(candidate),
            "delta_f1_pp": 100 * mean(candidate[i][1] - baseline[i][1] for i in candidate)}


def graphs(calls, source=None, terminal=None):
    if source is None:
        return [calls["g_" + (mask or "none")]["text"] for mask in MASKS]
    return [calls[f"s{source}_t{terminal}_{mask}"]["text"] if mask
            else calls[f"t{terminal}_none"]["text"] for mask in MASKS]


def recurrence(cells, ids):
    starts = Counter()
    totals = Counter()
    by_seed = {}
    for s, t in product(range(2), repeat=2):
        block = cells[s, t]
        if block.keys() != ids:
            raise ValueError("sample grid incomplete")
        outcomes = Counter()
        for uid in ids:
            state = block[uid]
            swap_terminal = cells[s, 1 - t][uid]
            swap_source = cells[1 - s, t][uid]
            if state["joint_correct"] != swap_source["joint_correct"]:
                raise ValueError("no-note answer changed across source draws")
            if state["agree_correct"]:
                outcomes["control_denominator"] += 1
                outcomes["unchanged_graph_new_seed_wrong"] += int(not swap_terminal["full_correct"])
            if not state["broken"]:
                continue
            starts[uid] += 1
            outcomes["starts"] += 1
            outcomes["new_terminal_harm"] += int(swap_terminal["broken"])
            outcomes["new_source_harm"] += int(swap_source["broken"])
            if not swap_terminal["joint_correct"]:
                outcomes["both_no_note_wrong_starts"] += 1
                outcomes["both_wrong_new_terminal_harm"] += int(swap_terminal["broken"])
                outcomes["both_wrong_new_source_harm"] += int(swap_source["broken"])
        totals.update(outcomes)
        by_seed[f"s{s}_t{t}"] = {**summarize_events(block), **dict(outcomes)}
    result = {name: totals[name] for name in (
        "starts", "new_terminal_harm", "new_source_harm", "control_denominator",
        "unchanged_graph_new_seed_wrong", "both_no_note_wrong_starts",
        "both_wrong_new_terminal_harm", "both_wrong_new_source_harm")}
    if len(starts) < 10:
        status = "inconclusive_sparse"
    elif totals["new_terminal_harm"] > totals["new_source_harm"]:
        status = "direction_supported"
    else:
        status = "direction_failed"
    return {"distinct_harmed_questions": len(starts), "question_count": len(ids),
            "direction": status, **result, "by_seed": by_seed}


def greedy_stats(records, refs, sources):
    if refs.keys() != records.keys() or records.keys() != sources.keys():
        raise ValueError("missing question")
    outcomes = {}
    empty = set()
    identical = set()
    for uid, r in records.items():
        outcomes[uid] = event(graphs(r["calls"]), refs[uid])
        notes = [sources[uid]["calls"][f"g_note_{role}"]["text"].strip() for role in ("a", "b")]
        if not all(notes):
            empty.add(uid)
        if notes[0] == notes[1]:
            identical.add(uid)
    ok = set(outcomes) - empty - identical
    clean = {i: outcomes[i] for i in ok}
    result = summarize_events(outcomes)
    result.update(support_screen=result["broken"] >= 5, any_empty_note=len(empty),
                  identical_notes=len(identical), distinct_nonempty=summarize_events(clean) if clean else {"n": 0})
    return result, outcomes
