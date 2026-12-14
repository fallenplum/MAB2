"""Check blind observations and process accounting before the scorer opens keys."""
import json
import math
from worker import (ANSWER, ROLE_A, ROLE_B, CAP, MODELS, READERS, TASKS, SIZES,
                    code_id, digest, messages, masked_notes, read_panel, read_traces, seed_for)
from infer import ANSWER_CAP, NOTE_CAP
from panel import digest as text_digest, question_hash


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def expected(reader):
    # label -> role, source, retained roles in presentation order, RNG channel, hidden bodies
    plan = {"g_" + (m or "none"): ("answer", "g", m, None, "") for m in ("ab", "a", "b", "")}
    if reader == "large":
        return plan
    require(reader == "small", "unknown reader")
    for group in ("g", "s0", "s1"):
        for role in "ab":
            name = group + "_note_" + role
            plan[name] = (role, "", "", None if group == "g" else name, "")
    plan["g_ba"] = ("answer", "g", "ba", None, "")
    for mask in ("a", "b", "ab"):
        plan["mask_" + mask] = ("answer", "g", "ab", None, mask)
    for t in ("t0", "t1", "t2"):
        plan[t + "_none"] = ("answer", "", "", t, "")
        if t != "t2":
            for s in ("s0", "s1"):
                for m in ("ab", "a", "b"):
                    plan[f"{s}_{t}_{m}"] = ("answer", s, m, t, "")
    return plan


def check_batch(task, reader, panel, data, parents, tokenizer):
    ids = [row["id"] for row in panel]
    require(data["panel"] == digest(panel), "blind input changed")
    inherited = [parents[uid] for uid in ids] if reader == "large" else None
    require(data["source"] == (digest(inherited) if inherited is not None else None),
            "large reader did not use matching parent batch")
    require([row["id"] for row in data["rows"]] == ids, "mismatched IDs")
    base = digest([task, reader, ids])[:20]
    plan = expected(reader)
    require(len(plan) == (29 if reader == "small" else 4), "wrong design size")
    times = {}
    widths = {}
    for item, obs in zip(panel, data["rows"]):
        require(obs["blind_digest"] == digest(item), "input mismatch")
        calls = obs["calls"]
        require(calls.keys() == plan.keys(), "incomplete or extra calls")
        source = parents[item["id"]]["calls"] if inherited is not None else calls
        for label, (role, group, kept, channel, hidden) in plan.items():
            r = calls[label]
            require(isinstance(r["text"], str) and r["role"] == role, "bad call role or text")
            require(r["sample_seed"] == seed_for(task, ids, channel), "incorrect RNG pairing")
            require(r["batch_id"] == base + "/" + label and r["batch_size"] == len(ids),
                    "call assigned to different batch")
            token_limit = ANSWER_CAP if role == "answer" else NOTE_CAP
            require(0 < r["input_tokens"] <= r["padded_context_width"] and
                    0 < r["output_tokens"] <= token_limit, "invalid token ledger")
            require(not r["reached_token_limit"] or r["output_tokens"] == token_limit, "bad limit flag")
            require(0 < r["batch_generation_seconds"] <= r["batch_service_seconds"], "invalid duration")
            widths[label] = max(widths.get(label, 0), r["input_tokens"])
            for measure in ("generation", "service"):
                elapsed = r[f"batch_{measure}_seconds"]
                alloc = r[f"allocated_{measure}_seconds"]
                require(math.isfinite(elapsed) and math.isclose(alloc * len(ids), elapsed)
                        and times.setdefault((label, measure), elapsed) == elapsed, "allocation mismatch")
            notes = [(k.upper(), source[group + "_note_" + k]["text"]) for k in kept]
            if hidden:
                target = calls["g_ab"]["input_tokens"]
                require(r["input_tokens"] == target, "mask changes rendered prompt length")
                notes = masked_notes(tokenizer, item, notes, hidden, target)
            instruction = {"a": ROLE_A, "b": ROLE_B, "answer": ANSWER}[role]
            require(digest(messages(item, instruction, notes)) == r["prompt_digest"],
                    "unexpected evidence, note, order or mask")
    for obs in data["rows"]:
        for label, r in obs["calls"].items():
            require(r["padded_context_width"] == widths[label], "invalid padded width")


def process_ledger(history):
    require(history["cap"] == CAP, "unknown process budget")
    attempts = history["attempts"]
    require([a["reader"] for a in attempts if a["status"] == "complete"] == list(READERS),
            "inference incomplete")
    for a in attempts:
        require(a["status"] in ("complete", "failed", "budget_timeout") and a["elapsed_seconds"] > 0,
                "unresolved attempt")
        require(a["model"] == MODELS[a["reader"]] and a["code"] == code_id(), "reader identity changed")
        if a["status"] == "complete":
            require(a["returncode"] == 0, "invalid completed attempt")
    elapsed = sum(a["elapsed_seconds"] for a in attempts)
    require(elapsed <= CAP, "process cap exceeded")
    return dict(cap_seconds=CAP, process_seconds=elapsed, gpu_process_hours=elapsed / 3600,
                attempts=[{k: a[k] for k in ("reader", "model", "status", "elapsed_seconds")} for a in attempts])


def verify_panel_receipt(path, expected_digest):
    # prepare.materialize hashes UTF-8 JSONL bytes directly. The worker's
    # digest is for structured observations and would quote this string again.
    require(text_digest(path.read_bytes().decode("utf-8")) == expected_digest, "prepared panel differs")


def checked_study(root, models):
    ledger = process_ledger(json.loads((root / "execution.json").read_bytes()))
    receipt = json.loads((root / "preparation.json").read_bytes())
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(models / MODELS["small"], local_files_only=True, padding_side="left")
    records = {}
    software = {}
    seen = set()
    for task in TASKS:
        panel = read_panel(root / task)
        verify_panel_receipt(root / task / "panel.jsonl", receipt[task]["blind_digest"])
        group = {question_hash(r["question"]) for r in panel}
        require(len(group) == 256 and not seen.intersection(group), "repeated question")
        seen.update(group)
        records[task] = {}
        for reader in READERS:
            entries = read_traces(root, task, reader, panel)
            size = SIZES[reader]
            folder = root / task / reader
            batches = {f"{i:04d}.json" for i in range(0, len(panel), size)}
            require({p.name for p in folder.iterdir() if p.suffix in {".json", ".pending"}} == batches,
                    "incomplete or unexpected batch inventory")
            for start in range(0, len(panel), size):
                batch = json.loads((folder / f"{start:04d}.json").read_bytes())
                require(software.setdefault(reader, batch["software"]) == batch["software"], "runtime changed")
                check_batch(task, reader, panel[start:start + size], batch, records[task].get("small"), tokenizer)
            records[task][reader] = entries
    ledger["software"] = software
    ledger["selection"] = {task: {k: v for k, v in receipt[task].items() if k != "blind_digest"}
                           for task in TASKS}
    return records, ledger
