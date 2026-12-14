"""Create two private, exposure-filtered training-split panels and separate scorer keys."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "collaboration_value_20261211"))
from panel import array_items, content_hash, digest, question_hash, retrieve
from infer import indexed_rows


SIZE = 256


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different contents already exist for {path.name}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def jsonlines(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def select(source, task, blocked, forbidden, contents):
    group_ranks = {}
    counts = Counter()
    ids = set()
    for row in array_items(source):
        uid = row["_id"]
        if uid in ids:
            raise ValueError("duplicate raw ID")
        ids.add(uid)
        group = question_hash(row["question"])
        excluded = uid in blocked or group in forbidden or content_hash(row) in contents
        if excluded:
            forbidden.add(group)
            counts["excluded_rows"] += 1
            continue
        rank = (digest("mab2-jr1-20261213:" + task + ":" + uid), uid)
        if group not in group_ranks or rank < group_ranks[group]:
            group_ranks[group] = rank
    pool = sorted(r for g, r in group_ranks.items() if g not in forbidden)
    if len(pool) < SIZE:
        raise ValueError("insufficient new groups")
    selected = [uid for _, uid in pool[:SIZE]]
    chosen = set(selected)
    by_id = {r["_id"]: r for r in array_items(source) if r["_id"] in chosen}
    if len(by_id) != SIZE:
        raise ValueError("cannot materialize panel")
    return [by_id[uid] for uid in selected], {
        "source_rows": len(ids), "eligible_groups": len(pool), "excluded_rows": counts["excluded_rows"]
    }


def materialize(task, rows, aliases_path, out):
    aliases = {}
    if task == "2wiki":
        wanted = {r["answer_id"] for r in rows if r.get("answer_id")}
        with aliases_path.open(encoding="utf-8") as stream:
            for line in stream:
                obj = json.loads(line)
                if obj["Q_id"] in wanted:
                    aliases[obj["Q_id"]] = obj["aliases"] + obj["demonyms"]
    panel, keys = [], []
    for r in rows:
        context = retrieve(r["question"], r["context"])
        refs = list(dict.fromkeys([r["answer"]] + aliases.get(r.get("answer_id"), [])))
        if not all(isinstance(a, str) and a.strip() for a in refs):
            raise ValueError("malformed answer references")
        panel.append(dict(id=r["_id"], question=r["question"], context=context))
        keys.append(dict(id=r["_id"], references=refs))
    out.mkdir(parents=True, exist_ok=True)
    write_once(out / "panel.jsonl", jsonlines(panel))
    write_once(out / "keys.jsonl", jsonlines(keys))
    return {"panel_size": len(panel), "retrieved_counts": dict(Counter(min(4, len(r["context"])) for r in rows)),
            "questions_with_aliases": sum(len(k["references"]) > 1 for k in keys),
            "blind_digest": digest(jsonlines(panel).decode("utf-8"))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hotpot", type=Path, required=True)
    cli.add_argument("--wiki-dir", type=Path, required=True)
    cli.add_argument("--exposures", type=Path, required=True)
    cli.add_argument("--prior-panel", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.hotpot.name != "hotpot_train_v1.1.json":
        raise ValueError("training split required")
    manifest = json.loads(args.exposures.read_bytes())
    previous = indexed_rows(args.prior_panel)
    if len(previous) != 64:
        raise ValueError("prior CV panel must have all 64 rows")
    blocked = set(manifest["ids"]) | set(previous)
    forbidden = set(manifest["question_group_hashes"]) | {question_hash(r["question"]) for r in previous.values()}
    contents = set(manifest["content_hashes"])
    summary = {}
    for task, source in (("hotpot", args.hotpot), ("2wiki", args.wiki_dir / "train.json")):
        started = time.perf_counter()
        rows, counts = select(source, task, blocked, forbidden, contents)
        groups = {question_hash(r["question"]) for r in rows}
        if groups & forbidden or len(groups) != SIZE:
            raise ValueError("unresolved group overlap")
        forbidden.update(groups)
        counts.update(materialize(task, rows, args.wiki_dir / "id_aliases.json", args.out / task))
        counts["prepare_seconds"] = time.perf_counter() - started
        summary[task] = counts
        print(task, counts, flush=True)
    receipt = args.out / "preparation.json"
    if not receipt.exists():
        write_once(receipt, (json.dumps(summary, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
