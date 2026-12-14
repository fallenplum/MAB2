"""Take fresh training groups under the original ranking, blocking all JR1 groups."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "joint_removal_20261213"))
from worker import TASKS, indexed_rows, read_panel
from prepare import materialize, question_hash, select, write_once


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("hotpot", "wiki-dir", "exposures", "prior-panel", "parent", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    if args.hotpot.name != "hotpot_train_v1.1.json":
        raise ValueError("training file required")
    union = json.loads(args.exposures.read_bytes())
    cv = list(indexed_rows(args.prior_panel).values())
    previous = cv + [row for task in TASKS for row in read_panel(args.parent / task)]
    if len(previous) != 576:
        raise ValueError("missing previous exposure")
    blocked = set(union["ids"]) | {r["id"] for r in previous}
    forbidden = set(union["question_group_hashes"]) | {question_hash(r["question"]) for r in previous}
    contents = set(union["content_hashes"])
    receipt = {}
    for task, source in (("hotpot", args.hotpot), ("2wiki", args.wiki_dir / "train.json")):
        start = time.perf_counter()
        rows, counts = select(source, task, blocked, forbidden, contents)
        groups = {question_hash(r["question"]) for r in rows}
        if groups & forbidden or len(groups) != 256 or any(r["_id"] in blocked for r in rows):
            raise ValueError("unexpected overlap")
        forbidden.update(groups)
        counts.update(materialize(task, rows, args.wiki_dir / "id_aliases.json", args.out / task))
        receipt[task] = dict(**counts, prepare_seconds=time.perf_counter() - start)
        print(task, counts, flush=True)
    write_once(args.out / "preparation.json", (json.dumps(receipt, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
