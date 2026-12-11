"""Post-hoc coverage of official supporting facts in the actual frozen worker inputs.

Run on the scoring side. Only aggregates leave this module. An optional
--prediction LABEL=FILE must contain all 64 already-frozen worker predictions.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from infer import digest, indexed_rows
from panel import PANEL_SIZE, answer_score, array_items, normalize


def coverage(row, blind, document_count=4):
    if row["question"] != blind["question"]:
        raise ValueError("Question differs between the source and blind panel")
    documents = dict(row["context"])
    if len(documents) != len(row["context"]):
        raise ValueError("Cannot map source sentence indices in duplicate-titled paragraphs")

    # Match actual emitted blocks, including the title delimiter and exact body.
    # Use sentence offsets so repeated sentence text cannot create a false hit.
    words_shown = {}
    blocks = blind["context"].split("\n\n")
    if len(blocks) != min(document_count, len(documents)):
        raise ValueError("Unexpected count of frozen evidence blocks")
    for block in blocks:
        matches = []
        for title, sentences in documents.items():
            prefix = f"[{title}] "
            if block.startswith(prefix):
                body = block[len(prefix):]
                words = " ".join(sentences).split()
                if body == " ".join(words[:100]):
                    matches.append((title, len(body.split())))
        if len(matches) != 1 or matches[0][0] in words_shown:
            raise ValueError("Frozen evidence block is missing, duplicated or inconsistent")
        title, word_count = matches[0]
        words_shown[title] = word_count

    facts = set(map(tuple, row["supporting_facts"]))
    if not facts:
        raise ValueError("Missing official supporting facts")
    titles = {title for title, _ in facts}
    counts = Counter(questions=1, gold_titles=len(titles), visible_titles=len(titles & words_shown.keys()),
                     gold_sentences=len(facts))
    for title, index in facts:
        sentences = documents.get(title, ())
        if not (isinstance(index, int) and 0 <= index < len(sentences) and sentences[index].split()):
            counts["unresolvable_references"] += 1
            continue
        if title not in words_shown:
            counts["sentence_outside_retrieved_titles"] += 1
            continue
        start = sum(len(s.split()) for s in sentences[:index])
        end = start + len(sentences[index].split())
        if end <= words_shown[title]:
            counts["visible_sentences"] += 1
        elif start < words_shown[title]:
            counts["sentence_partially_visible"] += 1
        else:
            counts["sentence_beyond_excerpt"] += 1
    counts["all_gold_titles"] = int(counts["visible_titles"] == len(titles))
    counts["all_gold_sentences"] = int(counts["visible_sentences"] == len(facts))
    counts["no_gold_sentence_visible"] = int(counts["visible_sentences"] == 0)
    return counts


def audit(source, panel, predictions, document_count=4):
    if len(panel) != PANEL_SIZE:
        raise ValueError(f"Expected all {PANEL_SIZE} panel rows")
    for label, rows in predictions.items():
        if rows.keys() != panel.keys():
            raise ValueError(f"Incomplete or mismatched prediction IDs for {label}")
        if any(row["input_digest"] != digest(panel[uid]) for uid, row in rows.items()):
            raise ValueError(f"Worker input mismatch for {label}")
    found = set()
    groups = defaultdict(Counter)
    outcomes = defaultdict(lambda: defaultdict(Counter))
    for row in array_items(source):
        uid = row["_id"]
        if uid not in panel:
            continue
        if uid in found:
            raise ValueError("Duplicate selected official ID")
        found.add(uid)
        counts = coverage(row, panel[uid], document_count)
        kind = row["type"]
        if kind not in ("bridge", "comparison"):
            raise ValueError("Unknown HotpotQA question type")
        answer_kind = "yes_no" if normalize(row["answer"]) in {"yes", "no"} else "other"
        sentence_group = "all_visible" if counts["all_gold_sentences"] else "incomplete"
        labels = ["all", "type/" + kind, "answer/" + answer_kind, f"type_answer/{kind}/{answer_kind}",
                  "sentences/" + sentence_group]
        for group in labels:
            groups[group].update(counts)
            for label, predictions_by_id in predictions.items():
                em, f1 = answer_score(predictions_by_id[uid]["prediction"], row["answer"])
                outcomes[group][label].update(questions=1, exact_matches=em, f1_sum=f1)
    if found != panel.keys():
        raise ValueError("Could not join the complete blind panel to the official split")
    results = {}
    metrics = ("questions", "gold_titles", "visible_titles", "all_gold_titles", "gold_sentences",
               "visible_sentences", "all_gold_sentences", "no_gold_sentence_visible", "sentence_partially_visible",
               "sentence_beyond_excerpt", "sentence_outside_retrieved_titles", "unresolvable_references")
    for group, counts in sorted(groups.items()):
        sample = {name: counts[name] for name in metrics}
        statuses = ("visible_sentences", "sentence_partially_visible", "sentence_beyond_excerpt",
                    "sentence_outside_retrieved_titles", "unresolvable_references")
        if sum(sample[name] for name in statuses) != sample["gold_sentences"]:
            raise ValueError("Gold supporting sentences were not fully accounted for")
        sample["performance"] = {label: {"n": v["questions"], "exact_matches": v["exact_matches"],
                                         "em": v["exact_matches"] / v["questions"],
                                         "f1": v["f1_sum"] / v["questions"]}
                                 for label, v in sorted(outcomes[group].items())}
        results[group] = sample
    return {"scope": "Frozen retrieval coverage; official supporting facts are annotated evidence, "
                     "not an exhaustive list of sufficient evidence.", "document_limit": document_count,
            "groups": results}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--panel", type=Path, required=True)
    cli.add_argument("--documents", choices=(4, 10), default=4, type=int)
    cli.add_argument("--prediction", action="append", default=[], metavar="LABEL=FILE")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    predictions = {}
    for spec in args.prediction:
        label, sep, path = spec.partition("=")
        if not sep or not label or not path or label in predictions:
            cli.error("Each prediction needs a distinct label and a path")
        predictions[label] = indexed_rows(Path(path))
    result = audit(args.source, indexed_rows(args.panel), predictions, args.documents)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
