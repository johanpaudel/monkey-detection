"""Render versioned, aggregate-only EDA from verified local data."""
import json
from pathlib import Path

base = Path("data")
data = json.loads((base / "raw/release-1/eda.json").read_text())
extra = json.loads((base / "research/auxiliary.json").read_text())
extra["primat_sample"] = json.loads((base / "research/primat-research/eda.json").read_text())
docs = Path("docs")
(docs / "eda.json").write_text(json.dumps({**data, **extra}, indent=2)+"\n")
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="560" viewBox="0 0 960 560">',
       '<title>Pokhara monkey detection development set</title>',
       '<rect width="960" height="560" fill="#f5f7f3"/>']


def text(x, y, s, size=16, weight=400, color="#163738"):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" '
               f'font-weight="{weight}" fill="{color}">{s}</text>')


def bar(x, y, width, color):
    svg.append(f'<rect x="{x}" y="{y}" width="{width:.1f}" height="22" fill="{color}"/>')


teal, gold = "#08776b", "#edb45a"
text(40, 45, "POKHARA    /    MONKEY DETECTION     •     DEVELOPMENT DATA", 15, 700, teal)
text(40, 93, "Which scenes will the detector learn from?", 33, 700)
all_images = data["total"]
text(40, 130, f'{all_images["images"]:,} photos    /    {all_images["boxes"]:,} monkey boxes    /    '
              f'{all_images["negatives"]:,} background candidates', 20)
text(40, 188, "Images per split", 20, 700)
text(500, 188, "Boxes covering less than 1% of a frame", 20, 700)
maximum = max(r["images"] for r in data["splits"].values())
for i, (name, row) in enumerate(data["splits"].items()):
    y = 225 + 54*i
    text(40, y+17, name.title())
    w = row["positives"]*260/maximum
    bar(100, y, w, teal)
    bar(100+w, y, row["negatives"]*260/maximum, gold)
    text(380, y+17, f'{row["images"]:,}', 17, 700)
for i, (name, frac) in enumerate([
        ("Original train", 810/12612),
        ("Unified train", data["splits"]["train"]["small"]/data["splits"]["train"]["boxes"]),
        ("PriMAT video", extra["primat"]["below_one_pct"]/extra["primat"]["boxes"])]):
    y = 225 + 54*i
    text(500, y+17, name)
    bar(625, y, frac*1200, teal if i==1 else "#789593")
    text(842, y+17, f"{frac:.1%}", 17, 700)
bar(40, 390, 20, teal)
text(68, 407, "Monkey")
bar(160, 390, 20, gold)
text(190, 407, "Background")
text(500, 407, "PriMAT is separate from training.", 15)
text(40, 477, "What remains unknown", 20, 700)
text(40, 511, "These image counts cannot establish recall or false alerts on Pokhara cameras.", 18)
text(40, 538, "Independent, continuous local video is still needed.", 18)
svg.append("</svg>")
(docs / "eda.svg").write_text("\n".join(svg)+"\n", encoding="utf8")
