"""Create the JR1 figure with the Python standard library, from aggregates only."""
from html import escape
import json
from math import ceil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PANELS = (("hotpot", "HotpotQA"), ("2wiki", "2Wiki"))
INK, DIM, RULE = "#162D41", "#465D6E", "#D1DDE4"
RUST, TEAL, BLUE, PURPLE = "#B04726", "#007665", "#185F9F", "#7952A1"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def main():
    tasks = {t: load(t) for t, _ in PANELS}
    audit = load("audit")["results"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="950" viewBox="0 0 1160 950">',
           '<title>Joint deletion across two development panels</title>',
           '<desc>Harm and repair counts, conditional recurrence and expected audit coverage.</desc>',
           '<rect width="1160" height="950" x="0" y="0" fill="#FFFFFF"/>']

    def text(x, y, value, size=17, color=INK, bold=False, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial, sans-serif" '
                   f'font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
                   f'{escape(str(value))}</text>')

    def line(x, y, x2, y2, color=RULE, width=1):
        out.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')

    def bar(x, y, w, color, height=10):
        if w > 0:
            out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{height}" fill="{color}"/>')

    text(36, 43, "What happens when both messages are removed?", 29, bold=True)
    text(36, 75, "JR1   /   Development data   /   256 questions per task   /   All readers see the original passages", 17, DIM)
    line(36, 98, 1124, 98)
    text(36, 136, "A    Greedy answers agree under AB, A alone and B alone", 21, bold=True)
    text(36, 165, "Counts of questions. Removing both messages can turn correct answers into errors or repair errors.", 16, DIM)
    text(36, 203, "Task and reader", 16, DIM, True)
    text(315, 203, "Agree", 16, DIM, True, "end")
    text(377, 203, "Correct to wrong", 16, RUST, True)
    text(762, 203, "Wrong to correct", 16, TEAL, True)
    rows = [(name, m, tasks[t]["greedy"][r]) for t, name in PANELS
            for r, m in (("small", "0.5B"), ("large", "3B"))]
    bound = max([1] + [max(a["broken"], a["repaired"]) for _, _, a in rows])
    for row, (name, m, a) in enumerate(rows):
        y = 236 + row * 31
        text(36, y, f"{name}   /   {m}")
        text(315, y, a["agree"], anchor="end")
        for x, k, c in ((377, "broken", RUST), (762, "repaired", TEAL)):
            w = 278 * a[k] / bound
            bar(x, y - 12, w, c, 13)
            text(x + w + 10, y, a[k], color=c, bold=True)
    line(36, 360, 1124, 360)
    text(36, 398, "B    How often did the same harm recur after a new draw?", 21, bold=True)
    text(36, 426, "0.5B reader. Starts are repeated observations on the same questions. Both comparisons use the same starts.", 16, DIM)
    text(36, 463, "Task", 16, DIM, True)
    text(300, 463, "Questions", 16, DIM, True, "end")
    text(377, 463, "Redraw final answer only", 16, BLUE, True)
    text(762, 463, "Redraw both messages only", 16, PURPLE, True)
    for row, (t, name) in enumerate(PANELS):
        y = 499 + row * 39
        a = tasks[t]["recurrence"]
        text(36, y, name)
        text(300, y, a["distinct_harmed_questions"], anchor="end")
        for x, k, c in ((377, "new_terminal_harm", BLUE), (762, "new_source_harm", PURPLE)):
            n = a["starts"]
            line(x, y - 6, x + 175, y - 6, "#E7EFF3", 13)
            bar(x, y - 12, 175 * a[k] / max(n, 1), c, 13)
            label = f"{a[k]}/{n}  ({100*a[k]/n:.1f}%)" if n else "No starts"
            text(x + 190, y, label, 16, c, True)
    line(36, 574, 1124, 574)
    text(36, 613, "C    Expected harms found under the same audit budget", 21, bold=True)
    text(36, 641, "0.5B reader. One audit per price block. Values average over all tied choices. No gold answer is used for selection.", 16, DIM)
    labels = [("evidence", "Shared evidence words"), ("random", "Random"), ("cheapest", "Lowest token price"),
              ("length", "Longest messages"), ("overlap", "All-word overlap"), ("copy", "Both copy the answer")]
    max_expected = max(audit[t]["small"]["methods"][k]["found"]["harm"] for t, _ in PANELS for k, _ in labels)
    upper = max(1, ceil(max_expected))
    for x, (t, name) in zip((377, 762), PANELS):
        data = audit[t]["small"]
        text(x, 682, f"{name}    {data['queries']} audits, {data['all_eligible']['harm']} harms", 16, DIM, True)
        for i, (key, label) in enumerate(labels):
            y = 716 + 31 * i
            value = data["methods"][key]["found"]["harm"]
            if x == 377:
                text(36, y, label, 16, bold=i == 0)
            w = 245 * value / upper
            c = BLUE if not i else DIM
            bar(x, y - 12, w, c, 12)
            text(x + w + 10, y, f"{value:.2f}", 16, c, i == 0)
    line(36, 899, 1124, 899)
    text(36, 930, "These are offline diagnostic counts. Finding a harmful deletion does not by itself correct the answer.", 16, DIM)
    out.append("</svg>")
    (ROOT / "jr1.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
