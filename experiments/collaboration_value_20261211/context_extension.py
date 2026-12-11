"""Matched HotpotQA context intervention. Prepare never loads model predictions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from infer import indexed_rows
from panel import PANEL_SIZE, array_items, paired_scores, retrieve
from summarize import CELLS, score


def ensure_write(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to replace different bytes at {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(payload)


def prepare(source, baseline, target):
    if source.name != "hotpot_train_v1.1.json" or baseline.resolve() == target.resolve():
        raise ValueError("Expected the official training file and a separate target directory")
    panel = indexed_rows(baseline / "panel.jsonl")
    if len(panel) != PANEL_SIZE or any(set(row) != {"id", "question", "context"} for row in panel.values()):
        raise ValueError("Expected the complete frozen blind panel")
    keys_path = baseline / "key.jsonl"
    if list(indexed_rows(keys_path)) != list(panel):
        raise ValueError("Key and panel order differ")
    expanded = {}
    counts = Counter()
    for row in array_items(source):
        uid = row["_id"]
        if uid not in panel:
            continue
        old = panel[uid]
        if uid in expanded or old["question"] != row["question"]:
            raise ValueError("Source question or ID mismatch")
        q, docs = row["question"], row["context"]
        if old["context"] != retrieve(q, docs):
            raise ValueError("Could not reproduce frozen top-four context")
        full = retrieve(q, docs, top_k=len(docs))
        blocks = full.split("\n\n")
        expected = [f"[{title}] " + " ".join(" ".join(sents).split()[:100])
                    for title, sents in docs]
        if Counter(blocks) != Counter(expected) or "\n\n".join(blocks[:4]) != old["context"]:
            raise ValueError("Expanded context changed the prefix or skipped a source document")
        expanded[uid] = dict(old, context=full)
        counts[len(blocks)] += 1
    if set(expanded) != set(panel):
        raise ValueError("Missing frozen panel members")
    text = "".join(json.dumps(expanded[uid], ensure_ascii=False) + "\n" for uid in panel)
    target.mkdir(exist_ok=True, parents=True)
    ensure_write(target / "panel.jsonl", text.encode("utf-8"))
    ensure_write(target / "key.jsonl", keys_path.read_bytes())
    return {"questions": len(panel), "source_document_counts": dict(sorted(counts.items())),
            "panel_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "source_order_preserved": True, "prefix_reproduced": True}


def compare_panel(gold, short, extended):
    changes = {cell: paired_scores(gold, {i: short[cell][i] for i in gold},
                                   {i: extended[cell][i] for i in gold}) for cell in CELLS}
    contrasts = {}
    for baseline in ("direct", "independent"):
        arms = {}
        for label, pred in (("four", short), ("all", extended)):
            arms[label] = paired_scores(gold, {i: pred[baseline][i] for i in gold},
                                        {i: pred["relay"][i] for i in gold})
        contrasts[baseline] = {**arms, "did_em_pp": arms["all"]["em_delta_pp"] - arms["four"]["em_delta_pp"],
                               "did_f1_pp": arms["all"]["f1_delta_pp"] - arms["four"]["f1_delta_pp"]}
    return {"n": len(gold), "within_system_change": changes, "relay_contrasts": contrasts,
            "directional_gate": (changes["relay"]["em_delta_pp"] > 0
                                 and all(v["did_em_pp"] > 0 for v in contrasts.values()))}


def compare(baseline, target, coverage_source=None):
    old = indexed_rows(baseline / "panel.jsonl")
    new = indexed_rows(target / "panel.jsonl")
    if list(old) != list(new) or len(old) != PANEL_SIZE:
        raise ValueError("Question IDs or order differ across arms")
    for uid, row in old.items():
        old_blocks = row["context"].split("\n\n")
        if row["question"] != new[uid]["question"] or new[uid]["context"].split("\n\n")[:len(old_blocks)] != old_blocks:
            raise ValueError("Question or frozen evidence prefix changed")
    if (baseline / "key.jsonl").read_bytes() != (target / "key.jsonl").read_bytes():
        raise ValueError("Scoring keys differ across arms")
    gold = {i: k["answer"] for i, k in indexed_rows(baseline / "key.jsonl").items()}
    summaries = {"four": score(baseline), "all": score(target)}
    if summaries["four"]["inference_code"] != summaries["all"]["inference_code"]:
        raise ValueError("Inference implementation changed across arms")
    predictions = []
    for root in (baseline, target):
        predictions.append({cell: {uid: row["prediction"] for uid, row in
                                   indexed_rows(root / (cell + ".jsonl")).items()} for cell in CELLS})
    for cell in CELLS:
        if summaries["four"]["systems"][cell]["precision"] != summaries["all"]["systems"][cell]["precision"]:
            raise ValueError(f"Quantization changed across arms in {cell}")
        # Identical batch composition and seeds matter for sampled decoding.
        def settings(root):
            return json.loads((root / (cell + ".jsonl.run.json")).read_text(encoding="utf-8"))["settings"]
        left, right = settings(baseline), settings(target)
        for field in ("seed", "batch_size", "shard_count", "shard_index", "quantization", "model", "strategy"):
            if left[field] != right[field]:
                raise ValueError(f"Unmatched {field} for {cell}")
    result = {"scope": "Same HotpotQA training panel, four passages versus all candidates",
              "panel": compare_panel(gold, *predictions)}
    for arm, result_arm in summaries.items():
        result[arm] = {"systems": result_arm["systems"], "execution": result_arm["execution"],
                       "gpu_process_hours": result_arm["total_gpu_process_hours_including_preflight"]}
    if coverage_source:
        from retrieval_audit import coverage
        groups = {"all_original_supporting_sentences_visible": {},
                  "incomplete_original_supporting_sentences": {}}
        seen = set()
        for row in array_items(coverage_source):
            uid = row["_id"]
            if uid in old:
                if uid in seen:
                    raise ValueError("Duplicate question encountered in original coverage source")
                seen.add(uid)
                counts = coverage(row, old[uid])
                group = ("all_original_supporting_sentences_visible" if counts["all_gold_sentences"]
                         else "incomplete_original_supporting_sentences")
                groups[group][uid] = gold[uid]
        if seen != set(gold):
            raise ValueError("Incomplete original coverage stratification")
        result["by_original_coverage"] = {name: compare_panel(subset, *predictions)
                                          for name, subset in groups.items() if subset}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--baseline", type=Path, required=True)
    prep.add_argument("--target", type=Path, required=True)
    analysis = commands.add_parser("compare")
    analysis.add_argument("--baseline", type=Path, required=True)
    analysis.add_argument("--target", type=Path, required=True)
    analysis.add_argument("--coverage-source", type=Path)
    analysis.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "prepare":
        result = prepare(args.source, args.baseline, args.target)
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        result = compare(args.baseline, args.target, args.coverage_source)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
