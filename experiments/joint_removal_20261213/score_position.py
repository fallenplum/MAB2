"""Compare the complete exploratory 3B question-placement factorial."""
import argparse
import json
from math import fsum, isclose
from pathlib import Path

from audit import save
from checks import require
from metrics import grade, paired
from panel import normalize
from position import CONDS, SIZE, inputs, prepare_batch, batch_key
from score import cost
from worker import CAP, MODELS, TASKS, digest, indexed_rows


def checked(root, task, tok, software):
    panel, small, large = inputs(root, task)
    observed, shifts = {}, []
    folder = root / "position" / task
    files = {f"{pos:04d}.json" for pos in range(0, len(panel), SIZE)}
    require({p.name for p in folder.iterdir()} == files, "unexpected position files")
    for start in range(0, len(panel), SIZE):
        rows = panel[start:start + SIZE]
        batch = json.loads((folder / f"{start:04d}.json").read_bytes())
        require(batch["task"] == task and batch["software"] == software, "runtime changed")
        matrix = prepare_batch(tok, rows, small, large)
        require([r["id"] for r in batch["rows"]] == [r["id"] for r in rows], "mismatched batch")
        for item, design in zip(batch["rows"], matrix):
            uid, calls = item["id"], item["calls"]
            require(set(calls) == set(CONDS), "wrong position conditions")
            original = large[uid]["calls"]
            notes = small[uid]["calls"]
            for k, call in calls.items():
                chat, n = design[k]
                require(call["batch_id"] == batch_key(task, rows, k) and
                        call["prompt_digest"] == digest(chat) and call["input_tokens"] == n,
                        "position condition mismatch")
                require(call["batch_size"] == SIZE and call["role"] == "answer" and
                        call["sample_seed"] is None and 0 < call["output_tokens"] <= 24,
                        "bad terminal call")
                for field in ("service", "generation"):
                    charge = call["batch_" + field + "_seconds"]
                    require(charge > 0 and isclose(call["allocated_" + field + "_seconds"] * SIZE, charge),
                            "service ledger mismatch")
            shifts.append(calls["last"]["input_tokens"] - original["g_ab"]["input_tokens"])
            observed[uid] = dict(ab=original["g_ab"], direct=original["g_none"], **calls,
                                 notes=(notes["g_note_a"], notes["g_note_b"]))
    return observed, dict(changed=sum(bool(x) for x in shifts), max_absolute=max(map(abs, shifts)),
                          delta_tokens=sum(shifts))


def contrasts(scores):
    ab, direct = scores["ab"], scores["direct"]
    result = {}
    for k, target in scores.items():
        if k != "direct":
            result[k + "_vs_direct"] = paired(target, direct)
    for x, y in (("last", "ab"), ("last_mask", "mask"), ("ab", "mask"), ("last", "last_mask")):
        result[x + "_vs_" + y] = paired(scores[x], scores[y])
    original_damage = {i for i in ab if direct[i][0] and not ab[i][0]}
    original_gain = {i for i in ab if not direct[i][0] and ab[i][0]}
    transitions = {}
    for k in CONDS:
        target = scores[k]
        transitions[k] = dict(original_damage=len(original_damage), original_gain=len(original_gain),
                              recovered=sum(target[i][0] for i in original_damage),
                              lost_gain=sum(not target[i][0] for i in original_gain),
                              new_damage_from_both_correct=sum(direct[i][0] and ab[i][0] and not target[i][0]
                                                               for i in ab),
                              new_gain_from_both_wrong=sum(not direct[i][0] and not ab[i][0] and target[i][0]
                                                           for i in ab))
    interaction = result["last_vs_ab"]["delta_em_pp"] - result["last_mask_vs_mask"]["delta_em_pp"]
    return dict(n=len(ab), paired=result, transitions=transitions, position_by_body_em_pp=interaction,
                correct={k: sum(x for x, f in score.values()) for k, score in scores.items()})


def analyze(rows, refs):
    require(rows.keys() == refs.keys() and len(rows) > 0, "position keys missing")
    n = len(rows)
    names = ("direct", "ab", *CONDS)
    scores, measured = {}, {}
    for key in names:
        scores[key] = {i: grade(r[key]["text"], refs[i]) for i, r in rows.items()}
        terminal = cost(r[key] for r in rows.values())
        standalone = cost(c for row in rows.values() for c in (
            [row[key]] if key == "direct" else [*row["notes"], row[key]]))
        measured[key] = dict(em_pct=100 * sum(x for x, _ in scores[key].values()) / n,
                             f1_pct=100 * fsum(f for _, f in scores[key].values()) / n,
                             terminal=terminal, standalone_with_real_note_generation=standalone)
    types = {}
    for typ, yn in (("yes_no", True), ("other", False)):
        ids = [i for i, rr in refs.items() if (normalize(rr[0]) in {"yes", "no"}) == yn]
        if ids:
            types[typ] = contrasts({k: {i: sc[i] for i in ids} for k, sc in scores.items()})
    actual = cost(row[k] for row in rows.values() for k in CONDS)
    require(actual["calls"] == 3 * n, "incomplete additional calls")
    return dict(**contrasts(scores), by_type=types, systems=measured, additional_research=actual)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    history = json.loads((args.root / "position" / "execution.json").read_bytes())
    parent = json.loads((args.out / "summary.json").read_bytes())
    require(history["status"] == "complete" and history["returncode"] == 0 and
            history["parent_seconds"] == parent["process_seconds"] and
            history["model"] == MODELS["large"] and history["quantization"] == "nf4" and
            history["batch_size"] == SIZE and history["cap_seconds"] == CAP, "incomplete position experiment")
    combined = parent["process_seconds"] + history["elapsed_seconds"]
    require(combined <= CAP, "budget exceeded")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.models / MODELS["large"], local_files_only=True, padding_side="left")
    frames = {t: checked(args.root, t, tok, parent["software"]["large"]) for t in TASKS}
    result = {}
    for task, (frame, shifts) in frames.items():
        refs = {i: r["references"] for i, r in indexed_rows(args.root / task / "keys.jsonl").items()}
        group = analyze(frame, refs)
        baseline = json.loads((args.out / (task + ".json")).read_bytes())["systems"]
        require(group["correct"]["direct"] == baseline["large_none"]["correct"] and
                group["correct"]["ab"] == baseline["large_ab"]["correct"], "parent cells changed")
        result[task] = dict(**group, intact_prompt_length_shift=shifts)
    ledger = parent["actual_research"]
    extra = {k: sum(result[t]["additional_research"][k] for t in TASKS) for k in ledger}
    require(extra["service_seconds"] <= history["elapsed_seconds"], "time exceeds process duration")
    total = {k: ledger[k] + extra[k] for k in ledger}
    summary = dict(study="JR1-B", exploratory=True, combined_process_seconds=combined,
                   combined_gpu_process_hours=combined / 3600, position_ledger=history, additional=extra,
                   combined=total, results=result)
    save(args.out / "position.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
