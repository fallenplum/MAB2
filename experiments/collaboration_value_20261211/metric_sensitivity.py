"""Post-hoc metric sensitivity of paired edge credit under one fixed graph edit."""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

from infer import indexed_rows
from panel import SPECIAL, answer_score, normalize
from stale_audit import GRAPHS, load_item_em


def exact_f1(prediction, gold):
    p, g = normalize(prediction), normalize(gold)
    if p != g and (p in SPECIAL or g in SPECIAL):
        return Fraction(0)
    p_tokens, g_tokens = p.split(), g.split()
    overlap = sum((Counter(p_tokens) & Counter(g_tokens)).values())
    return Fraction(2 * overlap, len(p_tokens) + len(g_tokens)) if overlap else Fraction(0)


def summarize(outcomes):
    n = len(outcomes)
    if not n:
        raise ValueError("Expected paired outcomes")
    nonadditive = sum(d + r != a + b for d, a, b, r in outcomes)
    edges = {}
    for edge, only, other in (("A", 1, 2), ("B", 2, 1)):
        counts = Counter()
        abs_change = Fraction(0)
        for y in outcomes:
            old, new = y[only] - y[0], y[3] - y[other]
            counts["positive_to_negative"] += int(old > 0 > new)
            counts["negative_to_positive"] += int(old < 0 < new)
            counts["zero_to_nonzero"] += int(old == 0 and new != 0)
            counts["nonzero_to_zero"] += int(old != 0 and new == 0)
            counts["both_zero"] += int(old == new == 0)
            counts["same_strict_sign"] += int(old * new > 0)
            abs_change += abs(new - old)
        if sum(counts.values()) != n:
            raise ValueError("Sign categories fail to partition the panel")
        mean_change = abs_change / n
        edges[edge] = {**counts, "strict_sign_flips": counts["positive_to_negative"] + counts["negative_to_positive"],
                       "mean_absolute_credit_change": float(mean_change),
                       "mean_absolute_credit_change_exact": str(mean_change)}
    return {"questions": n, "nonadditive_questions": nonadditive, "edges": edges}


def evaluate(root, arm):
    # This checks the input, panel size, graph roles and source of both reused notes.
    binary = load_item_em(root)
    keys = indexed_rows(root / "key.jsonl")
    graphs = [indexed_rows(root / (cell + ".jsonl")) for cell in GRAPHS]
    rational = []
    for uid, em_row in binary.items():
        gold = keys[uid]["answer"]
        values = []
        for em, graph in zip(em_row, graphs):
            pred = graph[uid]["prediction"]
            official_em, official_f1 = answer_score(pred, gold)
            exact = exact_f1(pred, gold)
            if em != official_em or not math.isclose(float(exact), official_f1, rel_tol=1e-15, abs_tol=0):
                raise ValueError("Exact scoring differs from the frozen scorer")
            values.append(exact)
        rational.append(values)
    return {"arm": arm, "status": "post_hoc_development_sensitivity",
            "scope": ("Prompted by CV1 binary EM ties. Both context arms reuse the same 64 questions. "
                      "This is an offline four-graph outcome diagnostic, not a new primary endpoint "
                      "or independent replication. Conditioning edit changes the other edge from off to on. "
                      "A and B share the same second-order interaction per item; their absolute credit "
                      "changes coincide algebraically."),
            "metrics": {"em": summarize(list(binary.values())), "token_f1_exact": summarize(rational)}}


def self_test():
    f = Fraction
    pairs = (("the owl", "Owl!", f(1)), ("brown owl", "owl", f(2, 3)),
             ("owl owl bird", "owl owl fox owl", f(4, 7)), ("yes no", "yes", f(0)),
             ("yes", "yes", f(1)), ("", "", f(0)))
    if any(exact_f1(p, g) != score for p, g, score in pairs):
        raise RuntimeError("Exact F1 differs from hand-calculated fractions")
    result = summarize([(0, f(3, 4), f(1, 2), f(1, 4)),
                        (f(1, 3), f(1, 3), f(1, 2), f(2, 3)), (0, f(1, 3), f(2, 3), f(2, 3))])
    a, b = result["edges"]["A"], result["edges"]["B"]
    if (a["zero_to_nonzero"], a["nonzero_to_zero"], b["same_strict_sign"], result["nonadditive_questions"]) != (1, 1, 2, 3):
        raise RuntimeError("Misclassified zero transitions or nonadditive items")
    if any(v["positive_to_negative"] != 1 or v["mean_absolute_credit_change_exact"] != "1/2" for v in (a, b)):
        raise RuntimeError("Incorrect sign flip or exact mean absolute change")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--private", type=Path)
    parser.add_argument("--arm", choices=("four", "all"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("Hand-calculated exact scores and four-graph credit transitions passed")
    else:
        if args.private is None or args.arm is None or args.out is None:
            parser.error("--private, --arm and --out are required")
        result = evaluate(args.private, args.arm)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
