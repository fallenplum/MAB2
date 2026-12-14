"""Blind JR1 worker. One checkpoint load per reader, atomic batches and a cumulative wall-clock cap."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

CV = Path(__file__).resolve().parents[1] / "collaboration_value_20261211"
sys.path.insert(0, str(CV))
from infer import ANSWER, ROLE_A, ROLE_B, Engine, digest, indexed_rows, messages, write_atomic


TASKS = ("hotpot", "2wiki")
READERS = ("small", "large")
SIZES = {"small": 16, "large": 8}
MODELS = {"small": "Qwen2.5-0.5B-Instruct", "large": "Qwen2.5-3B-Instruct"}
MASKS = ("ab", "a", "b", "")
CAP = 10800


def code_id():
    files = (Path(__file__), CV / "infer.py")
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)).hexdigest()


def seed_for(task, ids, channel):
    if channel is None:
        return None
    return int(digest([20261213, task, ids, channel])[:8], 16)


def read_panel(directory):
    rows = list(indexed_rows(directory / "panel.jsonl").values())
    if len(rows) != 256 or any(set(r) != {"id", "question", "context"} for r in rows):
        raise ValueError("Expected 256 unique blind inputs")
    return rows


def masked_notes(tokenizer, row, notes, remove, target):
    """Replace only bodies. Recheck the token length on the fully rendered chat."""
    def count(items):
        chat = messages(row, ANSWER, items)
        return len(tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True))

    result = list(notes)
    for i, (role, note) in enumerate(notes):
        if role.lower() not in remove or not note:
            continue
        result[i] = (role, "x")
        extra = target - count(result)
        if extra < 0:
            raise ValueError("neutral token cannot fit")
        result[i] = (role, "x" + " x" * extra)
        if count(result) != target:
            raise ValueError("unmatched neutral replacement length")
    return result


def run_batch(engine, task, reader, rows, inherited):
    ids = [r["id"] for r in rows]
    calls = {uid: {} for uid in ids}
    base = digest([task, reader, ids])[:20]

    def call(label, role, requests, channel=None):
        seed = seed_for(task, ids, channel)
        generated = engine.generate(requests, role, base + "/" + label, seed)
        if len(generated) != len(rows):
            raise ValueError("incomplete generation batch")
        for uid, req, record in zip(ids, requests, generated):
            if label in calls[uid]:
                raise ValueError("duplicate ledger record")
            record["prompt_digest"] = digest(req)
            calls[uid][label] = record

    def produce(source):
        for role, instruction in (("a", ROLE_A), ("b", ROLE_B)):
            name = source + "_note_" + role
            requests = [messages(r, instruction) for r in rows]
            call(name, role, requests, None if source == "g" else name)

    def answer(label, source, mask, channel=None, hide=""):
        requests = []
        for row in rows:
            uid = row["id"]
            parent = inherited[uid]["calls"] if reader == "large" else calls[uid]
            notes = [(role.upper(), parent[source + "_note_" + role]["text"]) for role in mask]
            if hide:
                target = calls[uid]["g_ab"]["input_tokens"]
                notes = masked_notes(engine.tokenizer, row, notes, hide, target)
            requests.append(messages(row, ANSWER, notes))
        call(label, "answer", requests, channel)

    if reader == "small":
        produce("g")
    for mask in MASKS:
        answer("g_" + (mask or "none"), "g", mask)
    if reader == "small":
        answer("g_ba", "g", "ba")
        for remove in ("a", "b", "ab"):
            answer("mask_" + remove, "g", "ab", hide=remove)
        for terminal in range(3):
            channel = f"t{terminal}"
            answer(channel + "_none", "", "", channel)
        for s in range(2):
            source = f"s{s}"
            produce(source)
            for terminal in range(2):
                channel = f"t{terminal}"
                for mask in ("ab", "a", "b"):
                    answer(f"{source}_{channel}_{mask}", source, mask, channel)
    return [{"id": r["id"], "blind_digest": digest(r), "calls": calls[r["id"]]} for r in rows]


def read_traces(root, task, reader, panel):
    result = {}
    size = SIZES[reader]
    for start in range(0, len(panel), size):
        rows = panel[start:start + size]
        path = root / task / reader / f"{start:04d}.json"
        data = json.loads(path.read_bytes())
        if data["reader"] != reader or data["task"] != task or data["code"] != code_id():
            raise ValueError("incompatible batch")
        if [r["id"] for r in data["rows"]] != [r["id"] for r in rows]:
            raise ValueError("batch membership changed")
        for source, row in zip(rows, data["rows"]):
            if row["blind_digest"] != digest(source):
                raise ValueError("incompatible question")
            result[row["id"]] = row
    return result


def generate(args):
    engine = Engine(SimpleNamespace(model=args.models / MODELS[args.reader],
                                    quantization="nf4" if args.reader == "large" else "none"))
    print(json.dumps(engine.software), flush=True)
    size = SIZES[args.reader]
    for task in TASKS:
        panel = read_panel(args.root / task)
        inherited = read_traces(args.root, task, "small", panel) if args.reader == "large" else {}
        for start in range(0, len(panel), size):
            rows = panel[start:start + size]
            path = args.root / task / args.reader / f"{start:04d}.json"
            meta = dict(task=task, reader=args.reader, code=code_id(), panel=digest(rows),
                        source=digest([inherited[r["id"]] for r in rows]) if inherited else None,
                        software=engine.software)
            if path.exists():
                saved = json.loads(path.read_bytes())
                if {k: saved[k] for k in meta} != meta:
                    raise ValueError("resume mismatch")
                if [x["blind_digest"] for x in saved["rows"]] != [digest(r) for r in rows]:
                    raise ValueError("incomplete saved batch")
                continue
            outputs = run_batch(engine, task, args.reader, rows, inherited)
            write_atomic(path, json.dumps(dict(meta, rows=outputs), ensure_ascii=False) + "\n")
            print(args.reader, task, start + len(rows), "/", len(panel), flush=True)
        read_traces(args.root, task, args.reader, panel)


def run(args):
    path = args.root / "execution.json"
    history = json.loads(path.read_bytes()) if path.exists() else {"cap": CAP, "attempts": []}
    for reader in READERS:
        for task in TASKS:
            read_panel(args.root / task)
        if any(a["reader"] == reader and a.get("status") == "complete" for a in history["attempts"]):
            for task in TASKS:
                read_traces(args.root, task, reader, read_panel(args.root / task))
            continue
        remaining = CAP - sum(a["elapsed_seconds"] for a in history["attempts"])
        if remaining <= 0:
            raise RuntimeError("GPU process cap exhausted")
        attempt = dict(reader=reader, model=MODELS[reader], code=code_id(), start_unix=time.time(), status="started")
        history["attempts"].append(attempt)
        write_atomic(path, json.dumps(history, indent=2) + "\n")
        started = time.monotonic()
        try:
            with (args.root / (reader + ".log")).open("ab") as stream:
                completed = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                            "--root", str(args.root), "--models", str(args.models),
                                            "--reader", reader], timeout=remaining, stdout=stream, stderr=subprocess.STDOUT)
            attempt["status"] = "complete" if completed.returncode == 0 else "failed"
            attempt["returncode"] = completed.returncode
            completed.check_returncode()
        except subprocess.TimeoutExpired:
            attempt["status"] = "budget_timeout"
            raise
        finally:
            attempt["elapsed_seconds"] = time.monotonic() - started
            write_atomic(path, json.dumps(history, indent=2) + "\n")
        print(reader, "complete", attempt["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--reader", choices=READERS, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.reader:
        generate(args)
    else:
        run(args)
