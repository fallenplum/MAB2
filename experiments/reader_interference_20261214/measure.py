"""Check all JR2 cells before scoring paired reader effects. Export anonymous totals."""
import argparse
from itertools import chain
import json
from math import isclose, fsum
from pathlib import Path
import re

from runner import (ANSWER, CAP, CELLS, MODELS, READERS, ROLE_A, ROLE_B, SIZES, TASKS, chat_set, digest,
                    exchange, key_for, messages, prior, read_panel, require)
from audit import save
from checks import verify_panel_receipt
from metrics import grade, paired
from panel import normalize, question_hash
from score import cost
from worker import indexed_rows


def check_call(r, task, reader, rows, label, role, chat):
    limit = 24 if role == "answer" else 48
    require(r["batch_id"] == key_for(task, reader, rows, label) and r["batch_size"] == SIZES[reader],
            "batch mismatch")
    require(r["prompt_digest"] == digest(chat) and r["role"] == role and r["sample_seed"] is None,
            "different request or sampling")
    require(0 < r["input_tokens"] <= r["padded_context_width"] and 0 < r["output_tokens"] <= limit,
            "bad token ledger")
    for field in ("generation", "service"):
        t = r[f"batch_{field}_seconds"]
        require(t > 0 and isclose(t, r[f"allocated_{field}_seconds"] * len(rows)), "time mismatch")


def titles(row):
    return {t.strip().casefold() for t in re.findall(r"^\[(.*?)\] ", row["context"], re.M)}


def gap_summary(gaps):
    return dict(n=len(gaps), identical_length=gaps.count(0), signed_total=sum(gaps),
                mean_absolute=fsum(abs(x) for x in gaps) / len(gaps),
                max_absolute=max(abs(x) for x in gaps))


def validate_task(root, task, panel, tokenizers, runtime):
    notes = json.loads((root / task / "notes.json").read_bytes())
    by_id = {q["id"]: q for q in panel}
    require(notes.keys() == by_id.keys(), "note coverage")
    donors = exchange(notes)
    require(all(i != j and donors[j] == i for i, j in donors.items()), "invalid donor")
    shared = sum(bool(titles(by_id[i]) & titles(by_id[j])) for i, j in donors.items() if i < j)
    note_len = {i: sum(x["output_tokens"] for x in c.values()) for i, c in notes.items()}
    stats = dict(pairs=len(panel)//2, pairs_sharing_title=shared,
                 donor_output_token_gap=gap_summary([note_len[donors[i]]-note_len[i] for i in notes]))
    data = {}
    for reader in READERS:
        bs = SIZES[reader]
        tok = tokenizers[reader]
        ledger = {}
        folder = root / task / reader
        require({p.name for p in folder.iterdir()} == {f"{x:04d}.json" for x in range(0, len(panel), bs)},
                "incomplete output files")
        for start in range(0, len(panel), bs):
            rows = panel[start:start+bs]
            packet = json.loads((folder / f"{start:04d}.json").read_bytes())
            require(packet["model"] == MODELS[reader] and packet["panel"] == digest(rows) and
                    runtime.setdefault(reader, packet["software"]) == packet["software"], "reader mismatch")
            require(list(packet["rows"]) == [r["id"] for r in rows], "wrong row order")
            for r in rows:
                uid = r["id"]
                c = packet["rows"][uid]
                require(set(c) == set(CELLS) and set(notes[uid]) == {"a","b"}, "wrong call inventory")
                if reader == "small":
                    for label, role in (("a", ROLE_A), ("b", ROLE_B)):
                        check_call(notes[uid][label], task, reader, rows, label, label, messages(r, role))
                chats = chat_set(tok, r, notes, donors[uid])
                for name, prompt in chats.items():
                    check_call(c[name], task, reader, rows, name, "answer", prompt)
                require(c["M"]["input_tokens"] == c["R"]["input_tokens"], "mask price mismatch")
                ledger[uid] = c
        stats[reader + "_rendered_U_minus_R"] = gap_summary([
            c["U"]["input_tokens"] - c["R"]["input_tokens"] for c in ledger.values()])
        data[reader] = ledger
    return notes, data, stats


def contrasts(values, ids):
    out = dict(n=len(ids))
    if not ids:
        return out
    harms = {}
    for reader in READERS:
        cells = {k: {i: values[reader][k][i] for i in ids} for k in CELLS}
        correct = {k: sum(x for x, _ in sc.values()) for k, sc in cells.items()}
        em = {k: 100 * v / len(ids) for k, v in correct.items()}
        f1 = {k: 100 * fsum(y for _, y in sc.values()) / len(ids) for k, sc in cells.items()}
        pairs = {x+"-"+y: paired(cells[x], cells[y]) for x, y in
                 (("R","D"), ("R","M"), ("R","U"), ("U","M"), ("M","D"), ("U","D"))}
        require(abs(sum(pairs[k]["delta_em_pp"] for k in ("R-U", "U-M", "M-D")) -
                    pairs["R-D"]["delta_em_pp"]) < 1e-9, "decomposition violated")
        harms[reader] = {i for i in ids if cells["D"][i][0] and not cells["R"][i][0]}
        out[reader] = dict(correct=correct, em_pct=em, f1_pct=f1, paired=pairs)
    out["both_readers_harmed"] = len(harms["small"] & harms["large"])
    out["large_minus_small_R_D_pp"] = (out["large"]["paired"]["R-D"]["delta_em_pp"] -
                                       out["small"]["paired"]["R-D"]["delta_em_pp"])
    return out


def summarize(checked, refs):
    notes, data, stats = checked
    require(notes.keys() == refs.keys() and all(data[r].keys() == refs.keys() for r in READERS),
            "incomplete references")
    require(all(rr and all(v.strip() for v in rr) for rr in refs.values()), "blank reference")
    values, bills = {}, {}
    sources = [r for calls in notes.values() for r in calls.values()]
    for reader, records in data.items():
        values[reader], bills[reader] = {}, {}
        for k in CELLS:
            sc = {i: grade(records[i][k]["text"], refs[i]) for i in refs}
            values[reader][k] = sc
            terminal = [r[k] for r in records.values()]
            # U is a complete permutation of the original pool. M requires the original lengths.
            bills[reader][k] = dict(terminal=cost(terminal), standalone=cost(
                terminal if k == "D" else chain(sources, terminal)))
    actual = cost(chain(sources, (c for r in data.values() for obs in r.values() for c in obs.values())))
    require(actual["calls"] == len(refs) * 10, "wrong number of observations")
    ids = list(refs)
    by_type = {}
    for k, yn in (("yes_no", True), ("other", False)):
        by_type[k] = contrasts(values, [i for i in ids if (normalize(refs[i][0]) in {"yes","no"}) == yn])
    shared_correct = [i for i in ids if all(values[r]["D"][i][0] for r in READERS)]
    return dict(overall=contrasts(values, ids), by_type=by_type, control=stats,
                exploratory_both_direct_correct=contrasts(values, shared_correct),
                costs=bills, paid_producers=cost(sources), actual=actual)


def screens(results):
    require(set(results) == set(TASKS), "missing tasks")
    panels = [r["overall"] for r in results.values()]
    primary = all(r["large"]["correct"]["R"] < min(r["large"]["correct"][x] for x in ("D","M"))
                  for r in panels)
    secondary = all(r["large_minus_small_R_D_pp"] < 0 for r in panels)
    return dict(large_below_direct_and_mask_both=primary, larger_loss_on_large_both=secondary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "models", "parent", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()
    ledger = json.loads((args.root / "execution.json").read_bytes())
    require(ledger["cap_seconds"] == CAP and ledger["prior_seconds"] == prior(args.parent),
            "inconsistent prior cost")
    require([r["reader"] for r in ledger["attempts"]] == list(READERS), "attempts incomplete")
    for r in ledger["attempts"]:
        require(r["status"] == "complete" and r["returncode"] == 0 and r["elapsed_seconds"] > 0 and
                r["model"] == MODELS[r["reader"]] and r["batch"] == SIZES[r["reader"]], "invalid attempt")
    elapsed = sum(r["elapsed_seconds"] for r in ledger["attempts"])
    combined = elapsed + ledger["prior_seconds"]
    require(combined <= CAP, "budget exceeded")
    prep = json.loads((args.root / "preparation.json").read_bytes())
    from transformers import AutoTokenizer
    tokenizers = {r: AutoTokenizer.from_pretrained(args.models / MODELS[r], local_files_only=True,
                                                   padding_side="left") for r in READERS}
    seen = {question_hash(q["question"]) for t in TASKS for q in read_panel(args.parent / t)}
    old_ids = {q["id"] for t in TASKS for q in read_panel(args.parent / t)}
    checked, software = {}, {}
    for task in TASKS:
        panel = read_panel(args.root / task)
        verify_panel_receipt(args.root / task / "panel.jsonl", prep[task].pop("blind_digest"))
        groups = {question_hash(q["question"]) for q in panel}
        require(len(groups) == 256 and not groups & seen and not any(q["id"] in old_ids for q in panel),
                "unexpected overlap")
        seen.update(groups)
        checked[task] = validate_task(args.root, task, panel, tokenizers, software)
    print("Complete blind study verified", flush=True)
    results = {}
    for task in TASKS:
        keys = indexed_rows(args.root / task / "keys.jsonl")
        results[task] = summarize(checked[task], {i: v["references"] for i, v in keys.items()})
    total = {k: sum(x["actual"][k] for x in results.values()) for k in results["hotpot"]["actual"]}
    require(total["service_seconds"] <= elapsed and total["calls"] == 5120, "ledger mismatch")
    summary = dict(study="JR2", development_only=True, screens=screens(results), measured=total,
                   budget=ledger, process_seconds=elapsed, combined_process_seconds=combined,
                   combined_gpu_process_hours=combined/3600, software=software, selection=prep)
    for k, data in {**results, "summary":summary}.items():
        save(args.out / (k+".json"), data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
