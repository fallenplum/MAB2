"""Prepare a private HotpotQA train development panel and score paired answers.

The input loader accepts the official hotpot_train_v1.1.json array. The blind
file is the only dataset input needed by workers. Keep keys, prompts, item IDs
and predictions in private storage. No third-party packages are required.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import string
import unicodedata


PANEL_SIZE = 64
SALT = "mab2-collaboration-value-20261211:"
TOKEN = re.compile(r"[a-z0-9]+")
SPECIAL = {"yes", "no", "noanswer"}
PUNCTUATION = str.maketrans("", "", string.punctuation)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def array_items(path):
    """Stream an ordinary JSON array, validating separators and completeness."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buffer = ""
        position = 0
        eof = False

        def refill():
            nonlocal buffer, position, eof
            chunk = stream.read(1 << 20)
            buffer = buffer[position:] + chunk
            position = 0
            eof = not chunk

        def next_token():
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer) or eof:
                    return buffer[position:position + 1]
                refill()

        if next_token() != "[":
            raise ValueError("Expected a JSON array")
        position += 1
        if next_token() != "]":
            while True:
                next_token()
                while True:
                    try:
                        item, end = decoder.raw_decode(buffer, position)
                        break
                    except json.JSONDecodeError:
                        if eof:
                            raise
                        refill()
                position = end
                yield item
                delimiter = next_token()
                if delimiter == "]":
                    break
                if delimiter != ",":
                    raise ValueError("Expected comma or closing bracket")
                position += 1
        position += 1
        if next_token():
            raise ValueError("Unexpected data after JSON array")


def question_hash(question):
    return digest(" ".join(unicodedata.normalize("NFKC", question).split()).casefold())


def content_hash(row):
    # The existing MAB2 exposure manifest was computed on the parquet schema.
    context = {"title": [title for title, _ in row["context"]],
               "sentences": [sentences for _, sentences in row["context"]]}
    record = {"question": row["question"], "context": context}
    return digest(json.dumps(record, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")) + "\n")


def retrieve(question, documents, top_k=4):
    """BM25 with title once, all body sentences, k1=1.2, b=0.75, unique query terms."""
    if not documents:
        raise ValueError("No candidate evidence documents")
    query = set(TOKEN.findall(question.lower()))
    bodies = [" ".join(s.strip() for s in sentences) for _, sentences in documents]
    counts = [Counter(TOKEN.findall((title + " " + body).lower()))
              for (title, _), body in zip(documents, bodies)]
    lengths = [sum(count.values()) for count in counts]
    mean_length = sum(lengths) / len(lengths) or 1.0
    df = Counter(term for count in counts for term in count)
    scores = []
    for count, length in zip(counts, lengths):
        norm = 1.2 * (0.25 + 0.75 * length / mean_length)
        score = 0.0
        for term in sorted(query.intersection(count)):
            idf = math.log1p((len(documents) - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * 2.2 * count[term] / (count[term] + norm)
        scores.append(score)
    top = sorted(range(len(documents)), key=lambda i: (-scores[i], i))[:top_k]
    return "\n\n".join(f"[{documents[i][0]}] " + " ".join(bodies[i].split()[:100])
                        for i in top)


def normalize(answer):
    answer = re.sub(r"\b(a|an|the)\b", " ", answer.lower().translate(PUNCTUATION))
    return " ".join(answer.split())


def answer_score(prediction, gold):
    """Official HotpotQA answer EM and bag-of-words F1, each on [0,1]."""
    p, g = normalize(prediction), normalize(gold)
    em = int(p == g)
    if not em and (p in SPECIAL or g in SPECIAL):
        return em, 0.0
    overlap = sum((Counter(p.split()) & Counter(g.split())).values())
    if not overlap:
        return em, 0.0
    return em, 2 * overlap / (len(p.split()) + len(g.split()))


def paired_scores(gold, baseline, candidate):
    """Compute paired percentage-point changes on exactly matching ID sets."""
    if not gold or gold.keys() != candidate.keys() or gold.keys() != baseline.keys():
        raise ValueError("Paired scoring requires a complete nonempty rectangular panel")
    n = len(gold)
    corrections = damages = 0
    em_base = em_cand = f1_base = f1_cand = 0.0
    for uid, reference in gold.items():
        eb, fb = answer_score(baseline[uid], reference)
        ec, fc = answer_score(candidate[uid], reference)
        corrections += int(eb == 0 and ec == 1)
        damages += int(eb == 1 and ec == 0)
        em_base += eb
        em_cand += ec
        f1_base += fb
        f1_cand += fc
    return {"n": n, "baseline_em": em_base / n, "candidate_em": em_cand / n,
            "baseline_f1": f1_base / n, "candidate_f1": f1_cand / n,
            "em_delta_pp": 100 * (em_cand - em_base) / n,
            "f1_delta_pp": 100 * (f1_cand - f1_base) / n,
            "corrections": corrections, "damages": damages}


def prepare(source, exposures, out):
    if source.name != "hotpot_train_v1.1.json":
        raise ValueError("Expected the HotpotQA v1.1 training split")
    manifest = json.loads(exposures.read_text(encoding="utf-8"))
    excluded_ids = set(manifest["ids"])
    excluded_text = set(manifest["question_group_hashes"])
    excluded_content = set(manifest["content_hashes"])
    representatives = {}
    seen_ids = set()
    for row in array_items(source):
        uid = row["_id"]
        if uid in seen_ids:
            raise ValueError("Duplicate official training ID")
        seen_ids.add(uid)
        qh = question_hash(row["question"])
        if uid in excluded_ids or qh in excluded_text or content_hash(row) in excluded_content:
            excluded_text.add(qh)
            continue
        rank = (digest(SALT + uid), uid)
        if qh not in representatives or rank < representatives[qh]:
            representatives[qh] = rank
    pool = sorted(rank for qh, rank in representatives.items() if qh not in excluded_text)
    if len(pool) < PANEL_SIZE:
        raise ValueError("Too few eligible independent training question groups")
    selected = {uid: i for i, (_, uid) in enumerate(pool[:PANEL_SIZE])}
    blind, keys = {}, {}
    for row in array_items(source):
        uid = row["_id"]
        if uid in selected:
            blind[uid] = {"id": uid, "question": row["question"],
                          "context": retrieve(row["question"], row["context"])}
            keys[uid] = {"id": uid, "answer": row["answer"]}
    if set(blind) != set(selected) or set(keys) != set(selected):
        raise ValueError("Selection could not be reconstructed in preparation pass")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("panel.jsonl", blind), ("key.jsonl", keys)):
        data = "".join(json.dumps(rows[uid], ensure_ascii=False) + "\n" for uid in selected)
        target = out / name
        if target.exists():
            if target.read_bytes() != data.encode("utf-8"):
                raise ValueError(f"Refusing to replace changed {name}")
        else:
            with target.open("xb") as stream:
                stream.write(data.encode("utf-8"))
    report = {"source": source.name, "exclusions": exposures.name, "train_rows": len(seen_ids),
              "eligible_groups": len(pool), "panel_size": len(selected), "salt": SALT,
              "excluded_id_entries": len(excluded_ids),
              "excluded_question_entries": len(manifest["question_group_hashes"]),
              "excluded_content_entries": len(excluded_content),
              "panel_sha256": hashlib.sha256((out / "panel.jsonl").read_bytes()).hexdigest()}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--exposures", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(prepare(args.source, args.exposures, args.out), indent=2))
