"""Blind JR2 run. Generate a fixed two-note pool, exchange complete pairs, then compare readers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "joint_removal_20261213"))
from checks import process_ledger, require
from worker import (ANSWER, CAP, MODELS, READERS, ROLE_A, ROLE_B, SIZES, TASKS, Engine, digest,
                    masked_notes, messages, read_panel, write_atomic)


CELLS = ("D", "R", "M", "U")


def exchange(notes):
    def key(i):
        a, b = [notes[i][r]["output_tokens"] for r in "ab"]
        return a + b, a, i

    ids = sorted(notes, key=key)
    require(len(ids) >= 2 and len(ids) % 2 == 0, "uneven donor pool")
    return {uid: ids[j ^ 1] for j, uid in enumerate(ids)}


def chat_set(tokenizer, row, notes, donor):
    def pair(uid):
        return [(k.upper(), notes[uid][k]["text"]) for k in "ab"]
    real = pair(row["id"])
    intact = messages(row, ANSWER, real)
    length = len(tokenizer.apply_chat_template(intact, tokenize=True, add_generation_prompt=True))
    mask = masked_notes(tokenizer, row, real, "ab", length)
    return {"D": messages(row, ANSWER), "R": intact, "M": messages(row, ANSWER, mask),
            "U": messages(row, ANSWER, pair(donor))}


def key_for(task, reader, rows, label):
    return digest(["JR2", task, reader, [r["id"] for r in rows]])[:20] + "/" + label


def record(engine, task, reader, rows, label, role, chats, out):
    responses = engine.generate(chats, role, key_for(task, reader, rows, label), None)
    require(len(responses) == len(chats) == len(rows), "partial batch")
    for row, chat, response in zip(rows, chats, responses):
        response["prompt_digest"] = digest(chat)
        ledger = out[row["id"]]
        require(label not in ledger, "duplicated call")
        ledger[label] = response


def save_new(path, obj):
    require(not path.exists(), "would overwrite measured file")
    write_atomic(path, json.dumps(obj, ensure_ascii=False) + "\n")


def generate(args):
    reader = args.reader
    bs = SIZES[reader]
    engine = Engine(SimpleNamespace(model=args.models / MODELS[reader],
                                    quantization="nf4" if reader == "large" else "none"))
    for task in TASKS:
        folder = args.root / task
        panel = read_panel(folder)
        if reader == "small":
            notes = {r["id"]: {} for r in panel}
            for i in range(0, len(panel), bs):
                rows = panel[i:i+bs]
                for k, role in (("a", ROLE_A), ("b", ROLE_B)):
                    record(engine, task, reader, rows, k, k, [messages(r, role) for r in rows], notes)
                print("producers", task, i+bs, flush=True)
            save_new(folder / "notes.json", notes)
        else:
            notes = json.loads((folder / "notes.json").read_bytes())
        donors = exchange(notes)
        require(set(donors) == {r["id"] for r in panel}, "missing donors")
        for start in range(0, len(panel), bs):
            rows = panel[start:start+bs]
            output = {r["id"]: {} for r in rows}
            requests = [chat_set(engine.tokenizer, row, notes, donors[row["id"]]) for row in rows]
            for name in CELLS:
                record(engine, task, reader, rows, name, "answer", [c[name] for c in requests], output)
            require(all(d["R"]["input_tokens"] == d["M"]["input_tokens"] for d in output.values()),
                    "different mask length")
            packet = dict(rows=output, panel=digest(rows), model=MODELS[reader], software=engine.software)
            save_new(folder / reader / f"{start:04d}.json", packet)
            print(reader, task, start+bs, flush=True)


def prior(parent):
    history = process_ledger(json.loads((parent / "execution.json").read_bytes()))
    position = json.loads((parent / "position" / "execution.json").read_bytes())
    require(position["status"] == "complete" and history["process_seconds"] == position["parent_seconds"],
            "parent study incomplete")
    return history["process_seconds"] + position["elapsed_seconds"]


def run(args):
    output = args.root / "execution.json"
    require(not output.exists(), "JR2 attempt already exists")
    for task in TASKS:
        read_panel(args.root / task)
    ledger = dict(cap_seconds=CAP, prior_seconds=prior(args.parent), attempts=[])
    for reader in READERS:
        limit = CAP - ledger["prior_seconds"] - sum(t["elapsed_seconds"] for t in ledger["attempts"])
        require(limit > 0, "no remaining GPU budget")
        state = dict(reader=reader, model=MODELS[reader], batch=SIZES[reader], status="started")
        ledger["attempts"].append(state)
        write_atomic(output, json.dumps(ledger, indent=2) + "\n")
        start = time.monotonic()
        try:
            with (args.root / (reader + ".log")).open("xb") as log:
                completed = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--root", str(args.root),
                     "--models", str(args.models), "--parent", str(args.parent), "--reader", reader],
                    timeout=limit, stdout=log, stderr=subprocess.STDOUT)
            state.update(status="complete" if completed.returncode == 0 else "failed", returncode=completed.returncode)
            completed.check_returncode()
        except subprocess.TimeoutExpired:
            state["status"] = "budget_timeout"
            raise
        finally:
            state["elapsed_seconds"] = time.monotonic() - start
            write_atomic(output, json.dumps(ledger, indent=2) + "\n")
            print(state, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "models", "parent"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--reader", choices=READERS, help=argparse.SUPPRESS)
    a = parser.parse_args()
    generate(a) if a.reader else run(a)
