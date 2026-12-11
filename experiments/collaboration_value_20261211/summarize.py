"""Score only a complete frozen panel and publish aggregate comparisons."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from infer import digest, indexed_rows
from panel import answer_score, paired_scores


CELLS = ("direct", "independent", "relay", "relay_a", "relay_b", "strong")
SERVICE_ROLES = dict(direct=["answer"], independent=["sample_0", "sample_1", "sample_2"],
                     relay=["a", "b", "answer"], relay_a=["a", "answer"],
                     relay_b=["b", "answer"], strong=["answer"])


def call_cost(calls):
    return {field: sum(c[field] for c in calls) for field in
            ("input_tokens", "output_tokens", "allocated_generation_seconds", "allocated_service_seconds")
            } | {"calls": len(calls), "cap_reached": sum(c["reached_token_limit"] for c in calls)}


def score(root):
    panel, keys = indexed_rows(root / "panel.jsonl"), indexed_rows(root / "key.jsonl")
    if set(panel) != set(keys) or len(keys) != 64:
        raise ValueError("expected 64 paired inputs and targets")
    gold = {i: k["answer"] for i, k in keys.items()}
    systems, predictions, indicators = {}, {}, {}
    versions = set()
    relay_rows = indexed_rows(root / "relay.jsonl")
    for cell in CELLS:
        records = indexed_rows(root / (cell + ".jsonl"))
        if set(records) != set(keys):
            raise ValueError(f"incomplete {cell}")
        bench_calls, new_calls = [], []
        for i, r in records.items():
            expected_name = "Qwen2.5-3B-Instruct" if cell == "strong" else "Qwen2.5-0.5B-Instruct"
            expected_strategy = "direct" if cell == "strong" else cell
            if r["model"] != expected_name or r["strategy"] != expected_strategy or r["input_digest"] != digest(panel[i]):
                raise ValueError("strategy, model or input mismatch")
            calls = r["reused_note_calls"] + r["calls"]
            if [c["role"] for c in calls] != SERVICE_ROLES[cell]:
                raise ValueError(f"unexpected role sequence in {cell}")
            expected_reuse = SERVICE_ROLES[cell][:1] if cell in ("relay_a", "relay_b") else []
            if [c["role"] for c in r["reused_note_calls"]] != expected_reuse:
                raise ValueError(f"incorrect incremental cost attribution in {cell}")
            for note in r["reused_note_calls"]:
                original = [c for c in relay_rows[i]["calls"] if c["role"] == note["role"]]
                if original != [note]:
                    raise ValueError(f"altered inherited note or price in {cell}")
            if r["incremental_calls"] != len(r["calls"]) or r["service_calls"] != len(calls):
                raise ValueError(f"inconsistent reported call count in {cell}")
            bench_calls.extend(calls)
            new_calls.extend(r["calls"])
            versions.add(r["inference_code"])
        predictions[cell] = {i: r["prediction"] for i, r in records.items()}
        scores = {i: answer_score(p, gold[i]) for i, p in predictions[cell].items()}
        indicators[cell] = {i: s[0] for i, s in scores.items()}
        systems[cell] = {
            "n": len(scores), "correct": sum(s[0] for s in scores.values()),
            "em": mean(s[0] for s in scores.values()), "f1": mean(s[1] for s in scores.values()),
            "service": call_cost(bench_calls), "new_execution": call_cost(new_calls),
            "empty_predictions": sum(not p.strip() for p in predictions[cell].values()),
            "precision": sorted({r["quantization"] for r in records.values()})}
    if len(versions) != 1:
        raise ValueError("incompatible inference versions")
    comparisons = {c: paired_scores(gold, predictions[c], predictions["relay"])
                   for c in CELLS if c != "relay"}
    d, a, b, r = [indicators[x] for x in ("direct", "relay_a", "relay_b", "relay")]
    interaction = Counter(r[i] - a[i] - b[i] + d[i] for i in keys)
    edge_tables = {}
    for edge, only, opposite in (("a", a, b), ("b", b, a)):
        shifts = Counter((only[i] - d[i], r[i] - opposite[i]) for i in keys)
        edge_tables[edge] = {"credit_off_on_counts": {f"{x},{y}": n for (x, y), n in sorted(shifts.items())},
                             "strict_sign_flips": sum(n for (x, y), n in shifts.items() if x * y < 0)}
    def total_tokens(c):
        s = systems[c]["service"]
        return s["input_tokens"] + s["output_tokens"]
    # Report Pareto status on separate cost axes to avoid machine-time/token pricing assumptions.
    strong, relay = systems["strong"], systems["relay"]
    no_worse = strong["em"] >= relay["em"] and strong["f1"] >= relay["f1"]
    cost_axes = {"tokens": (total_tokens("strong"), total_tokens("relay")),
                 "batch_service_seconds": (strong["service"]["allocated_service_seconds"],
                                           relay["service"]["allocated_service_seconds"])}
    dominates = {k: no_worse and x <= y and (x < y or strong["em"] > relay["em"] or strong["f1"] > relay["f1"])
                 for k, (x, y) in cost_axes.items()}
    quality_gate = all(comparisons[c]["corrections"] - comparisons[c]["damages"] >= 2
                       and comparisons[c]["f1_delta_pp"] >= 0 for c in ("direct", "independent"))
    execution = json.loads((root / "execution.json").read_text(encoding="utf-8"))
    if any("seconds" not in row for row in execution["attempts"]):
        raise ValueError("execution ledger incomplete")
    actual_seconds = execution["preflight_seconds"] + sum(row["seconds"] for row in execution["attempts"])
    return {"scope": "single-seed HotpotQA training-split development panel", "systems": systems,
            "relay_vs": comparisons, "interaction_em_counts": dict(sorted(interaction.items())),
            "edges": edge_tables, "predefined_quality_gate_passed": quality_gate,
            "strong_dominates_relay_by_axis": dominates, "execution": execution,
            "total_gpu_process_hours_including_preflight": actual_seconds / 3600,
            "cap_hours": execution.get("max_gpu_seconds", 10800) / 3600, "inference_code": versions.pop()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(score(args.private), indent=2) + "\n", encoding="utf-8")
