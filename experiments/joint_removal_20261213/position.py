"""JR1-B. Three additional 3B calls per original input. No answer keys."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from checks import process_ledger, require
from worker import (ANSWER, CAP, MODELS, SIZES, TASKS, Engine, digest, messages,
                    read_panel, read_traces, write_atomic)


CONDS = ("mask", "last", "last_mask")
SIZE = SIZES["large"]


def prompt(row, notes, last):
    if not last:
        return messages(row, ANSWER, notes)
    body = f"Passages:\n{row['context']}"
    for role, note in notes:
        body += f"\n\nEvidence note {role}: {note}"
    body += f"\n\nQuestion: {row['question']}"
    return [{"role": "system", "content": ANSWER}, {"role": "user", "content": body}]


def prompt_set(tokenizer, row, source, original):
    notes = [(k.upper(), source[f"g_note_{k}"]["text"]) for k in "ab"]

    def length(chat):
        return len(tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True))

    def hide(last):
        target = length(prompt(row, notes, last))
        result = list(notes)
        for index, (role, note) in enumerate(notes):
            if not note:
                continue
            result[index] = (role, "x")
            extra = target - length(prompt(row, result, last))
            require(extra >= 0, "no room for mask")
            result[index] = (role, "x" + " x" * extra)
            require(length(prompt(row, result, last)) == target, "mask does not match")
        return prompt(row, result, last), target

    before = prompt(row, notes, False)
    require(original["prompt_digest"] == digest(before), "original prompt mismatch")
    m, before_len = hide(False)
    lm, after_len = hide(True)
    require(before_len == original["input_tokens"], "original tokenizer mismatch")
    return {"mask": (m, before_len), "last": (prompt(row, notes, True), after_len),
            "last_mask": (lm, after_len)}


def inputs(root, task):
    panel = read_panel(root / task)
    small = read_traces(root, task, "small", panel)
    large = read_traces(root, task, "large", panel)
    return panel, small, large


def prepare_batch(tokenizer, rows, small, large):
    return [prompt_set(tokenizer, r, small[r["id"]]["calls"], large[r["id"]]["calls"]["g_ab"])
            for r in rows]


def batch_key(task, rows, label):
    return digest(["JR1-B", task, [r["id"] for r in rows]])[:20] + "/" + label


def generate(args):
    engine = Engine(SimpleNamespace(model=args.models / MODELS["large"], quantization="nf4"))
    print(engine.software, flush=True)
    for task in TASKS:
        panel, small, large = inputs(args.root, task)
        for start in range(0, len(panel), SIZE):
            path = args.root / "position" / task / f"{start:04d}.json"
            require(not path.exists(), "would overwrite a position batch")
            rows = panel[start:start + SIZE]
            batch = prepare_batch(engine.tokenizer, rows, small, large)
            out = [{"id": r["id"], "calls": {}} for r in rows]
            for label in CONDS:
                requests = [req[label][0] for req in batch]
                responses = engine.generate(requests, "answer", batch_key(task, rows, label), None)
                require(len(responses) == SIZE, "missing terminal output")
                for record, req, response in zip(out, batch, responses):
                    chat, expected_len = req[label]
                    require(response["input_tokens"] == expected_len, "rendered input length mismatch")
                    response["prompt_digest"] = digest(chat)
                    record["calls"][label] = response
            packet = dict(task=task, software=engine.software, rows=out)
            write_atomic(path, json.dumps(packet, ensure_ascii=False) + "\n")
            print(task, start + len(rows), "/", len(panel), flush=True)


def run(args):
    prev = process_ledger(json.loads((args.root / "execution.json").read_bytes()))
    remaining = CAP - prev["process_seconds"]
    folder = args.root / "position"
    require(remaining > 0 and not folder.exists(), "budget exhausted or previous attempt exists")
    folder.mkdir()
    state = dict(parent_seconds=prev["process_seconds"], cap_seconds=CAP, status="started",
                 model=MODELS["large"], quantization="nf4", batch_size=SIZE)
    write_atomic(folder / "execution.json", json.dumps(state, indent=2) + "\n")
    start = time.monotonic()
    try:
        with (folder / "worker.log").open("xb") as log:
            job = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                  "--root", str(args.root), "--models", str(args.models), "--generate"],
                                 timeout=remaining, stdout=log, stderr=subprocess.STDOUT)
        state.update(status="complete" if job.returncode == 0 else "failed", returncode=job.returncode)
        job.check_returncode()
    except subprocess.TimeoutExpired:
        state["status"] = "budget_timeout"
        raise
    finally:
        state["elapsed_seconds"] = time.monotonic() - start
        write_atomic(folder / "execution.json", json.dumps(state, indent=2) + "\n")
        print(state, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--generate", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    generate(a) if a.generate else run(a)
