"""Frozen, answer-blind graph and baseline inference for the HotpotQA development panel."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import string
import time


SEED = 20261211
STRATEGIES = ("direct", "independent", "relay", "relay_a", "relay_b")
ANSWER = "Use the passages to answer the question. Output only a short answer, without explanation."
ROLE_A = ("Extract the first-hop evidence connecting the question to a bridge entity. "
          "Write a brief evidence note grounded in the passages. Include names and relevant facts.")
ROLE_B = ("Find evidence that resolves the requested fact or comparison. "
          "Write a brief evidence note grounded in the passages. Include names and relevant facts.")
ANSWER_CAP = 24
NOTE_CAP = 48


def norm(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def vote(texts):
    keys = [norm(t) for t in texts]
    counts = Counter(keys)
    return texts[max(range(len(keys)), key=lambda i: counts[keys[i]])]


def messages(row, instruction, notes=()):
    user = f"Passages:\n{row['context']}\n\nQuestion: {row['question']}"
    for role, note in notes:
        user += f"\n\nEvidence note {role}: {note}"
    return [{"role": "system", "content": instruction}, {"role": "user", "content": user}]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def indexed_rows(path):
    result = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in result:
                raise ValueError(f"duplicate id in {path}")
            result[row["id"]] = row
    return result


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


class Engine:
    def __init__(self, args):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for the GPU ledger")
        self.device = torch.device("cuda:0")
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {"local_files_only": True, "torch_dtype": torch.float16, "device_map": {"": 0}}
        if args.quantization == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).eval()
        stops = self.model.generation_config.eos_token_id
        self.stops = {stops} if isinstance(stops, int) else set(stops)
        self.software = {"torch": torch.__version__, "transformers": transformers.__version__,
                         "gpu": torch.cuda.get_device_name(0)}
        torch.cuda.synchronize()

    def generate(self, requests, role, batch_key, seed=None):
        t_start = time.perf_counter()
        texts = [self.tokenizer.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in requests]
        enc = self.tokenizer(texts, add_special_tokens=False, return_tensors="pt", padding=True).to(self.device)
        width = enc.input_ids.shape[1]
        limit = NOTE_CAP if role in ("a", "b") else ANSWER_CAP
        if width + limit > self.model.config.max_position_embeddings:
            raise ValueError("full evidence does not fit model context")
        settings = dict(max_new_tokens=limit, do_sample=seed is not None, repetition_penalty=1.0,
                        temperature=1.0, top_p=1.0, top_k=0,
                        pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
        if seed is not None:
            self.torch.manual_seed(seed)
            settings.update(temperature=0.7, top_p=0.9)
        self.torch.cuda.synchronize()
        gen_start = time.perf_counter()
        with self.torch.inference_mode():
            gen = self.model.generate(**enc, **settings)
        self.torch.cuda.synchronize()
        gen_seconds = time.perf_counter() - gen_start
        masks = enc.attention_mask.sum(1).tolist()
        result = []
        for seq, n_in in zip(gen[:, width:].tolist(), masks):
            length = next((j + 1 for j, token in enumerate(seq) if token in self.stops), len(seq))
            raw = self.tokenizer.decode(seq[:length], skip_special_tokens=True).strip()
            result.append({"role": role, "text": raw, "input_tokens": n_in, "output_tokens": length,
                           "reached_token_limit": length == limit and seq[length - 1] not in self.stops,
                           "batch_id": batch_key, "batch_size": len(texts),
                           "batch_generation_seconds": gen_seconds,
                           "allocated_generation_seconds": gen_seconds / len(texts),
                           "padded_context_width": width, "sample_seed": seed})
        total = time.perf_counter() - t_start
        for record in result:
            record.update(batch_service_seconds=total, allocated_service_seconds=total / len(texts))
        return result


def evaluate_batch(engine, rows, args, cache):
    ids = [r["id"] for r in rows]
    batch_id = digest([args.strategy, args.seed, ids])[:20]
    calls = [[] for _ in rows]
    inherited = [[] for _ in rows]

    def call(role, instruction, notes=None, sample=False):
        notes = notes if notes is not None else [[] for _ in rows]
        requests = [messages(row, instruction, extra) for row, extra in zip(rows, notes)]
        key = f"{batch_id}/{role}"
        seed = int(digest([args.seed, ids, role])[:8], 16) if sample else None
        outputs = engine.generate(requests, role, key, seed)
        for ledger, output in zip(calls, outputs):
            ledger.append(output)
        return [x["text"] for x in outputs]

    if args.strategy == "independent":
        draws = [call(f"sample_{n}", ANSWER, sample=True) for n in range(3)]
        predictions = [vote(x) for x in zip(*draws)]
    else:
        notes = [[] for _ in rows]
        for role, prompt in (("a", ROLE_A), ("b", ROLE_B)):
            if args.strategy == "relay":
                values = call(role, prompt)
            elif args.strategy == "relay_" + role:
                values = []
                for index, row in enumerate(rows):
                    parent = cache[row["id"]]
                    if (parent["strategy"] != "relay" or parent["input_digest"] != digest(row)
                            or parent["model"] != Path(args.model).name
                            or parent["quantization"] != args.quantization
                            or parent["inference_code"] != args.inference_code):
                        raise ValueError("incompatible relay cache")
                    matches = [x for x in parent["calls"] if x["role"] == role]
                    if len(matches) != 1:
                        raise ValueError("expected exactly one observed note")
                    inherited[index].append(matches[0])
                    values.append(matches[0]["text"])
            else:
                continue
            for extra, value in zip(notes, values):
                extra.append((role.upper(), value))
        predictions = call("answer", ANSWER, notes=notes)
    return [{"id": r["id"], "input_digest": digest(r), "strategy": args.strategy,
             "model": Path(args.model).name, "quantization": args.quantization,
             "inference_code": args.inference_code,
             "prediction": p, "calls": c, "reused_note_calls": h,
             "incremental_calls": len(c), "service_calls": len(c) + len(h)}
            for r, p, c, h in zip(rows, predictions, calls, inherited)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategy", choices=STRATEGIES, required=True)
    ap.add_argument("--relay-input", type=Path)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quantization", choices=("none", "nf4"), default="none")
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    args = ap.parse_args()
    if args.batch_size < 1 or not 0 <= args.shard_index < args.shard_count:
        ap.error("invalid batch or shard dimensions")
    if bool(args.relay_input) != (args.strategy in ("relay_a", "relay_b")):
        ap.error("single-edge strategies require --relay-input")
    args.inference_code = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    panel = list(indexed_rows(args.input).values())
    if not panel or any(set(r) != {"id", "question", "context"} for r in panel):
        raise ValueError("expected answer-blind records with only id, question, context")
    rows = panel[args.shard_index::args.shard_count]
    if not rows:
        raise ValueError("empty shard")
    cache = indexed_rows(args.relay_input) if args.relay_input else {}
    settings = dict(model=Path(args.model).name, input_digest=digest(panel), quantization=args.quantization,
                    strategy=args.strategy, seed=args.seed, batch_size=args.batch_size, shard_count=args.shard_count,
                    shard_index=args.shard_index, inference_code=args.inference_code,
                    cache_digest=digest(cache) if cache else None)
    meta = args.output.with_suffix(args.output.suffix + ".run.json")
    if args.output.exists() and not meta.exists():
        raise ValueError("missing ledger metadata for existing output")
    history = {"settings": settings, "attempts": []}
    if meta.exists():
        history = json.loads(meta.read_text(encoding="utf-8"))
        if history["settings"] != settings:
            raise ValueError("resume settings changed; use a separate output")
    existing = indexed_rows(args.output) if args.output.exists() else {}
    if not set(existing) <= {r["id"] for r in rows}:
        raise ValueError("unexpected row in resume output")
    for row in rows:
        if row["id"] in existing and existing[row["id"]]["input_digest"] != digest(row):
            raise ValueError("resume input mismatch")
    if len(existing) == len(rows):
        print(f"complete {len(rows)}")
        return
    started = time.perf_counter()
    attempt = {"start_unix": time.time(), "initial_rows": len(existing)}
    history["attempts"].append(attempt)

    def checkpoint():
        attempt.update(elapsed_seconds=time.perf_counter() - started, final_rows=len(existing))
        write_atomic(meta, json.dumps(history, indent=2) + "\n")

    checkpoint()
    try:
        engine = Engine(args)
        attempt.update(model_setup_seconds=time.perf_counter() - started, **engine.software)
        checkpoint()
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i+args.batch_size]
            present = [r["id"] in existing for r in batch]
            if all(present):
                continue
            if any(present):
                raise ValueError("incomplete batch in resume file")
            outputs = evaluate_batch(engine, batch, args, cache)
            updated = dict(existing)
            updated.update((r["id"], r) for r in outputs)
            write_atomic(args.output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in updated.values()))
            existing = updated
            checkpoint()
            print(f"{args.strategy} {len(existing)}/{len(rows)}", flush=True)
        attempt["complete"] = True
    except Exception as exc:
        attempt["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        checkpoint()


if __name__ == "__main__":
    main()
