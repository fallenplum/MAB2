"""Post hoc. Attribute R-D counts to the four baseline correctness strata, keeping every question."""
import argparse
import json
from pathlib import Path
from runner import CELLS, READERS, TASKS, SIZES, read_panel, require
from measure import grade, indexed_rows, save
from worker import read_traces


def stratify(scores, names=CELLS):
    groups = {k: [] for k in ("11","10","01","00")}
    for uid, x in scores.items():
        group = "".join(str(x[r]["D"]) for r in READERS)
        groups[group].append(uid)
    out = {}
    for group, ids in groups.items():
        row = {"n":len(ids)}
        for r in READERS:
            correct = {k: sum(scores[i][r][k] for i in ids) for k in names}
            row[r] = dict(correct=correct, real_delta=correct["R"]-correct["D"])
        row["large_minus_small_net"] = row["large"]["real_delta"] - row["small"]["real_delta"]
        out[group] = row
    return out


def parent_task(parent, task):
    rows = read_panel(parent / task)
    refs = {i: v["references"] for i, v in indexed_rows(parent / task / "keys.jsonl").items()}
    official = json.loads((Path(__file__).resolve().parents[1] / "joint_removal_20261213" /
                           (task+".json")).read_bytes())
    data = {row["id"]: {} for row in rows}
    require(data.keys() == refs.keys(), "parent keys missing")
    for reader in READERS:
        rec = read_traces(parent, task, reader, rows)
        for uid, obs in rec.items():
            data[uid][reader] = {k: grade(obs["calls"][label]["text"],refs[uid])[0]
                                 for k,label in (("D","g_none"),("R","g_ab"))}
    cells = stratify(data, ("D","R"))
    for r in READERS:
        for k, suffix in (("D","none"),("R","ab")):
            require(sum(g[r]["correct"][k] for g in cells.values()) ==
                    official["systems"][r+"_"+suffix]["correct"], "JR1 baseline mismatch")
        expected = official["paired"][r+"_ab_vs_none"]
        require(sum(max(g[r]["real_delta"],0) for g in cells.values()) == expected["corrected"] and
                sum(max(-g[r]["real_delta"],0) for g in cells.values()) == expected["damaged"],
                "JR1 changes mismatch")
    return cells


def read_task(root, task, official):
    rows = read_panel(root / task)
    refs = {i: v["references"] for i, v in indexed_rows(root / task / "keys.jsonl").items()}
    data = {row["id"]: {} for row in rows}
    require(data.keys() == refs.keys(), "missing keys")
    for reader in READERS:
        bs = SIZES[reader]
        for start in range(0, len(rows), bs):
            batch = json.loads((root / task / reader / f"{start:04d}.json").read_bytes())["rows"]
            require(list(batch) == [r["id"] for r in rows[start:start+bs]], "wrong IDs")
            for uid, calls in batch.items():
                data[uid][reader] = {k: grade(calls[k]["text"],refs[uid])[0] for k in CELLS}
    cells = stratify(data)
    require(sum(x["n"] for x in cells.values()) == official["overall"]["n"], "total mismatch")
    for r in READERS:
        for k in CELLS:
            total = sum(x[r]["correct"][k] for x in cells.values())
            require(total == official["overall"][r]["correct"][k], "score mismatch")
        positive = sum(max(g[r]["real_delta"],0) for g in cells.values())
        negative = sum(max(-g[r]["real_delta"],0) for g in cells.values())
        expected = official["overall"][r]["paired"]["R-D"]
        require((positive,negative) == (expected["corrected"],expected["damaged"]), "direction mismatch")
    return cells


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parent", required=True, type=Path)
    a = p.parse_args()
    results = {t:read_task(a.root,t,json.loads((a.out / (t+".json")).read_bytes())) for t in TASKS}
    save(a.out / "strata.json", dict(exploratory=True, key_order=list(READERS), tasks=results))
    previous = {t:parent_task(a.parent,t) for t in TASKS}
    save(a.out / "strata_jr1.json", dict(exploratory=True, key_order=list(READERS), tasks=previous))
    print(json.dumps(previous))
