"""Draw JR2 means and paired contrasts using only the public JSON and standard library."""
from html import escape
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PANELS = {"hotpot":"HotpotQA", "2wiki":"2Wiki"}
NAMES = {"D":"Direct", "R":"Own notes", "U":"Other question", "M":"Masked"}
COLORS = {"D":"#204E80", "R":"#B44923", "U":"#087664", "M":"#708395"}
INK, DIM, RULE = "#172D42", "#425B71", "#CFDAE4"


def main():
    results = {t: json.loads((HERE / (t+".json")).read_bytes())["overall"] for t in PANELS}
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="835" viewBox="0 0 1160 835">',
           '<title>JR2. Direct answering, same-question notes, cross-question notes and masked notes</title>',
           '<rect x="0" y="0" width="1160" height="835" fill="#FFFFFF"/>']

    def text(x, y, value, size=17, color=INK, bold=False, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial, sans-serif" '
                   f'font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
                   f'{escape(str(value))}</text>')

    def rule(x, y, x2, y2):
        out.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{RULE}" stroke-width="1"/>')

    def rect(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    text(35,43,"How do the same messages affect different readers?",29,bold=True)
    text(35,75,"JR2   /   256 fresh questions per task   /   All readers see the same retrieved passages",17,DIM)
    rule(35,96,1125,96)
    text(35,132,"A    Exact match (%)",21,bold=True)
    for j, key in enumerate(NAMES):
        x = (348,505,697,953)[j]
        rect(x,118,15,15,COLORS[key])
        text(x+24,132,NAMES[key],17)
    groups = [(t,reader,label) for t in PANELS for reader,label in (("small","0.5B"),("large","3B"))]
    mx = max(results[t][r]["em_pct"][k] for t,r,_ in groups for k in NAMES)
    top = max(20, int(mx // 10 + 1) * 10)
    for n in range(0,top+1,10):
        y=424-235*n/top
        rule(73,y,1124,y)
        text(58,y+6,n,16,DIM,anchor="end")
    for idx,(task,r,label) in enumerate(groups):
        mid=203+idx*263
        for j,key in enumerate(NAMES):
            x=mid-108+j*55
            score=results[task][r]["em_pct"][key]
            h=235*score/top
            rect(x,424-h,49,h,COLORS[key])
            text(x+24.5,414-h,f"{score:.1f}",15,COLORS[key],True,"middle")
        text(mid,454,f"{PANELS[task]}   /   {label}",17,INK,True,"middle")
    rule(35,486,1125,486)
    text(35,525,"B    Net change in correct answers per 256 questions",21,bold=True)
    text(35,554,"The total equals the sum of the three contrasts on the right. Each column compares the same questions.",16,DIM)
    cols = [(410,"Own − direct","R-D"), (633,"Own − other","R-U"),
            (868,"Other − masked","U-M"),(1110,"Masked − direct","M-D")]
    text(36,603,"Task and reader",16,DIM,True)
    for x,label,k in cols:
        text(x,603,label,16,DIM,True,"end")
    rule(35,618,1125,618)
    for idx,(task,r,label) in enumerate(groups):
        y = 648 + idx*34
        text(36,y,f"{PANELS[task]}   /   {label}")
        for x,_,k in cols:
            p=results[task][r]["paired"][k]
            delta=p["corrected"]-p["damaged"]
            text(x,y,f"{delta:+d}" if delta else "0",18,INK,k=="R-D","end")
    rule(35,773,1125,773)
    text(35,808,"Notes come from two 0.5B roles. The cross-question control exchanges intact pairs with similar total token lengths.",16,DIM)
    out.append("</svg>")
    (HERE/"jr2.svg").write_text("\n".join(out)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
