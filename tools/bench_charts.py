#!/usr/bin/env python3
"""Draw the benchmark charts and tables of docs/benchmarks.md from one data file (stdlib only).

    bench_charts.py [DATA] [--out DIR] [--page PAGE] [--check]

DATA (default docs/benchmarks.json) holds every measured figure, its conditions and its source. For each chart it
writes DIR/<name>-light.svg and DIR/<name>-dark.svg (default docs/assets/bench), and it rewrites, in PAGE (default
docs/benchmarks.md), the table between the markers `<!-- bench:<name> -->` and `<!-- /bench:<name> -->` with the same
numbers: a chart, its table and the data file can't disagree. --check writes nothing and exits 1 when a file on disk
differs from what the data gives (a chart or a table edited by hand, or the data changed without a redraw).

The data file:
    {"meta": {...},
     "series": {"<key>": {"label": "...", "color": "lapilli|llamacpp|ninfer|previous", "reported": false}, ...},
     "charts": [{"name": "...", "title": "...", "subtitle": "...", "footer": "...",
                 "panels": [{"title": "...", "note": "...", "axis": "tokens per second, higher is better",
                             "ratio": false (true: the values are ratios, "x1.95"),
                             "series": ["<key>", ...],
                             "rows": [{"label": "...", "values": {"<key>": 123.4 | null},
                                       "details": {"<key>": "short note beside the value"}}]}]}]}
A null value draws no bar and says why ("details", or "not run"). A "reported" series is a figure published by
someone else on another machine: drawn hatched, labelled so, never mixed with ours without its note.
"""
import argparse
import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 960
PAD = 32                      # card padding
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

# Colors: validated as a categorical set (lightness band, chroma, colour-blind separation on all pairs) against these
# surfaces; the aqua of reported figures sits under 3:1 on the light surface, so every bar carries its value as text
# and every chart has its table (docs/benchmarks.md).
THEMES = {
    "light": {"surface": "#fbf9f6", "ring": "rgba(28,25,23,0.10)", "t1": "#1c1917", "t2": "#57534e", "t3": "#6f6862",
              "grid": "#ebe6df", "base": "#c9c2b9",
              "lapilli": "#ea580c", "llamacpp": "#257de0", "ninfer": "#00b894", "previous": "#7d6bb8", "hatch_bg": "#dff5ef"},
    "dark": {"surface": "#1c1a18", "ring": "rgba(255,255,255,0.10)", "t1": "#f5f2ee", "t2": "#c9c2ba", "t3": "#a8a097",
             "grid": "#33302c", "base": "#4f4a44",
             "lapilli": "#f0712c", "llamacpp": "#338ced", "ninfer": "#00a888", "previous": "#8f7fd0", "hatch_bg": "#123a32"},
}

BAR = 16          # bar thickness (px)
BAR_GAP = 2       # surface gap between the bars of one row
ROW_GAP = 14      # between rows
RADIUS = 4        # rounded data end; the baseline end stays square


# --- text measurement (SVG text has no layout). Advance widths of DejaVu Sans, the widest of the usual fallbacks (Linux
# browsers draw system-ui with it), in em: measured this way a label never runs into its neighbour, whatever the font. ---
_EM = {c: w / 2048 for c, w in {
    " ": 651, "!": 821, '"': 942, "#": 1716, "$": 1303, "%": 1946, "&": 1597, "'": 563, "(": 799, ")": 799, "*": 1024,
    "+": 1716, ",": 651, "-": 739, ".": 651, "/": 690, ":": 690, ";": 690, "<": 1716, "=": 1716, ">": 1716, "?": 1087,
    "@": 2048, "[": 799, "]": 799, "_": 1024, "{": 1303, "}": 1303, "|": 690, "~": 1716, "·": 651, "×": 1716,
    "a": 1255, "b": 1300, "c": 1126, "d": 1300, "e": 1260, "f": 721, "g": 1300, "h": 1298, "i": 569, "j": 569,
    "k": 1186, "l": 569, "m": 1995, "n": 1298, "o": 1253, "p": 1300, "q": 1300, "r": 842, "s": 1067, "t": 803,
    "u": 1298, "v": 1212, "w": 1675, "x": 1212, "y": 1212, "z": 1075,
    "A": 1401, "B": 1405, "C": 1430, "D": 1577, "E": 1294, "F": 1178, "G": 1587, "H": 1540, "I": 604, "J": 604,
    "K": 1343, "L": 1141, "M": 1767, "N": 1532, "O": 1612, "P": 1235, "Q": 1612, "R": 1423, "S": 1300, "T": 1251,
    "U": 1499, "V": 1401, "W": 2025, "X": 1403, "Y": 1251, "Z": 1403}.items()}
_DIGIT = 1303 / 2048


def text_width(s, size, bold=False):
    w = 0.0
    for c in s:
        if c.isdigit():
            w += _DIGIT
        elif c in _EM:
            w += _EM[c]
        elif ord(c) > 0x2E80:
            w += 1.0          # CJK: one em
        else:
            w += 0.65         # anything else: a wide letter
    return w * size * (1.12 if bold else 1.0)


def wrap(s, size, width):
    lines, line = [], ""
    for word in s.split():
        trial = f"{line} {word}".strip()
        if line and text_width(trial, size) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    return lines


def esc(s):
    return html.escape(str(s), quote=True)


def fmt(v, ratio=False):
    if v is None:
        return ""
    if ratio:
        return f"x{v:.2f}"
    if v >= 100:
        return f"{math.floor(v + 0.5):,}"          # halves up: the pages' own rounding
    return f"{math.floor(v * 10 + 0.5) / 10:.1f}"


def nice_step(top, ticks=5):
    raw = top / ticks
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            return m * mag
    return 10 * mag


class Svg:
    def __init__(self):
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, cls, size, weight=400, anchor="start"):
        a = "" if anchor == "start" else f' text-anchor="{anchor}"'
        w = "" if weight == 400 else f' font-weight="{weight}"'
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}"{w}{a}>{esc(s)}</text>')

    def label(self, x, y, s, cls, size, weight=400):
        """A value beside its bar, over the gridlines: its outline in the surface's colour keeps it readable."""
        self.text(x, y, s, f"{cls} over", size, weight)


def bar_path(x0, y, x1, h, r=RADIUS):
    w = x1 - x0
    r = min(r, w / 2, h / 2)
    if w <= 0:
        return ""
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} "
            f"Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")


def hexagon(cx, cy, r):
    pts = [(cx + r * math.cos(math.radians(60 * k + 30)), cy + r * math.sin(math.radians(60 * k + 30))) for k in range(6)]
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"


def paint(s, theme_name):
    """A series' fill: its colour, or its colour hatched (inline, so the class rule can't override it) when reported."""
    if s.get("reported"):
        return f'style="fill: url(#hatch-{s["color"]}-{theme_name})"'
    return f'class="c-{s["color"]}"'


def draw_panel(svg, panel, series, y, theme_name, label_w):
    """One panel (a title, a note, a legend, grouped horizontal bars, an axis); returns the y below it."""
    inner = WIDTH - 2 * PAD
    x_left = PAD
    svg.text(x_left, y + 16, panel["title"], "t1", 16, 650)
    y += 26
    for line in wrap(panel.get("note", ""), 12.5, inner):
        svg.text(x_left, y + 13, line, "t3", 12.5)
        y += 18
    y += 8
    keys = panel["series"]
    # legend: one row, wrapped if it must
    lx = x_left
    for k in keys:
        s = series[k]
        label = s["label"]
        w = 12 + 8 + text_width(label, 13) + 22
        if lx + w > x_left + inner and lx > x_left:
            lx = x_left
            y += 22
        svg.add(f'<rect x="{lx:.1f}" y="{y + 2:.1f}" width="12" height="12" rx="3" {paint(s, theme_name)}/>')
        svg.text(lx + 20, y + 12.5, label, "t2", 13)
        lx += w
    y += 30
    rows, ratio = panel["rows"], bool(panel.get("ratio"))
    values = [v for r in rows for v in r["values"].values() if v is not None]
    vmax = max(values) if values else 1.0
    # room on the right for the longest value label after the longest bar
    longest_label = max((text_width(fmt(v, ratio) + "  " + r.get("details", {}).get(k, ""), 12.5)
                         for r in rows for k, v in r["values"].items() if v is not None), default=40)
    plot_x0 = x_left + label_w
    plot_x1 = x_left + inner - min(longest_label + 10, 170)
    step = nice_step(vmax)
    top = step * math.ceil(vmax / step)
    scale = (plot_x1 - plot_x0) / top
    group_h = len(keys) * BAR + (len(keys) - 1) * BAR_GAP
    plot_top = y
    plot_h = len(rows) * group_h + (len(rows) - 1) * ROW_GAP
    # gridlines and the baseline first (recessive), then the bars
    t = 0.0
    while t <= top + 1e-9:
        gx = plot_x0 + t * scale
        svg.add(f'<line x1="{gx:.1f}" y1="{plot_top - 6:.1f}" x2="{gx:.1f}" y2="{plot_top + plot_h + 4:.1f}" '
                f'class="{"base" if t == 0 else "grid"}" stroke-width="1"/>')
        svg.text(gx, plot_top + plot_h + 20, fmt(t) if t >= 1000 else f"{t:g}", "t3", 12, anchor="middle")
        t += step
    for i, r in enumerate(rows):
        gy = plot_top + i * (group_h + ROW_GAP)
        svg.text(plot_x0 - 12, gy + group_h / 2 + 4.5, r["label"], "t2", 13, anchor="end")
        for j, k in enumerate(keys):
            s = series[k]
            by = gy + j * (BAR + BAR_GAP)
            v = r["values"].get(k)
            detail = r.get("details", {}).get(k, "")
            if v is None:
                svg.label(plot_x0 + 6, by + BAR - 4, detail or "not run", "t3", 11.5)
                continue
            bx1 = plot_x0 + max(v * scale, 2)
            tip = f'{s["label"]}, {r["label"]}: {fmt(v, ratio)}' + (f" ({detail})" if detail else "")
            svg.add(f'<path d="{bar_path(plot_x0, by, bx1, BAR)}" {paint(s, theme_name)}><title>{esc(tip)}</title></path>')
            strong = not s.get("reported") and s["color"] == "lapilli"
            vx = bx1 + 6
            svg.label(vx, by + BAR - 3.5, fmt(v, ratio), "t1" if strong else "t2", 12.5, 650 if strong else 400)
            if detail:
                svg.label(vx + text_width(fmt(v, ratio), 12.5, strong) + 6, by + BAR - 3.5, detail, "t3", 11.5)
    y = plot_top + plot_h + 26
    svg.text(plot_x1, y + 10, panel.get("axis", "tokens per second, higher is better"), "t3", 12, anchor="end")
    return y + 22


def draw_chart(chart, series, meta, theme_name):
    th = THEMES[theme_name]
    body = Svg()
    inner = WIDTH - 2 * PAD
    y = PAD
    # the mark: three lava hexagons, as on the banner
    body.add(f'<path d="{hexagon(PAD + 11, y + 14, 11)}" class="c-lapilli"/>')
    body.add(f'<path d="{hexagon(PAD + 27, y + 6, 6)}" class="c-lapilli" opacity="0.75"/>')
    body.add(f'<path d="{hexagon(PAD + 28, y + 22, 4)}" class="c-lapilli" opacity="0.6"/>')
    body.text(PAD + 44, y + 22, chart["title"], "t1", 22, 700)
    y += 40
    for line in wrap(chart.get("subtitle", ""), 14, inner):
        body.text(PAD, y + 14, line, "t2", 14)
        y += 20
    y += 14
    label_w = max(text_width(r["label"], 13) for p in chart["panels"] for r in p["rows"]) + 18
    for panel in chart["panels"]:
        y = draw_panel(body, panel, series, y, theme_name, label_w)
        y += 18
    for line in wrap(chart.get("footer", ""), 12, inner):
        body.text(PAD, y + 12, line, "t3", 12)
        y += 17
    height = math.ceil(y + PAD - 8)
    patterns = []
    for name in ("lapilli", "llamacpp", "ninfer", "previous"):
        patterns.append(
            f'<pattern id="hatch-{name}-{theme_name}" patternUnits="userSpaceOnUse" width="6" height="6" '
            f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{th["hatch_bg"] if name == "ninfer" else th["surface"]}"/>'
            f'<line x1="0" y1="0" x2="0" y2="6" stroke="{th[name]}" stroke-width="3"/></pattern>')
    label = chart.get("aria", chart["title"])
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
            f'role="img" aria-label="{esc(label)}">\n'
            f'<title>{esc(chart["title"])}</title>\n<desc>{esc(chart.get("subtitle", ""))}</desc>\n'
            f'<style>\n'
            f'text {{ font-family: {FONT}; }}\n'
            f'.t1 {{ fill: {th["t1"]}; }} .t2 {{ fill: {th["t2"]}; }} .t3 {{ fill: {th["t3"]}; }}\n'
            f'.grid {{ stroke: {th["grid"]}; }} .base {{ stroke: {th["base"]}; }}\n'
            f'.over {{ paint-order: stroke; stroke: {th["surface"]}; stroke-width: 4px; stroke-linejoin: round; }}\n'
            f'.c-lapilli {{ fill: {th["lapilli"]}; }} .c-llamacpp {{ fill: {th["llamacpp"]}; }} .c-ninfer {{ fill: {th["ninfer"]}; }} '
            f'.c-previous {{ fill: {th["previous"]}; }}\n'
            f'</style>\n<defs>{"".join(patterns)}</defs>\n'
            f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="12" fill="{th["surface"]}" '
            f'stroke="{th["ring"]}"/>\n')
    return head + "\n".join(body.parts) + "\n</svg>\n"


def table(chart, series):
    """The chart's numbers as Markdown tables (one per panel): its table view."""
    out = []
    for panel in chart["panels"]:
        keys = panel["series"]
        out.append(f"**{panel['title']}**")
        out.append("")
        out.append("| | " + " | ".join(series[k]["label"] for k in keys) + " |")
        out.append("|---|" + "---:|" * len(keys))
        pick = min if "lower is better" in panel.get("axis", "") else max
        for r in panel["rows"]:
            cells = []
            vals = [v for k in keys if (v := r["values"].get(k)) is not None]
            best = pick(vals) if len(vals) > 1 else None          # the best of the row in bold, whoever's it is
            for k in keys:
                v = r["values"].get(k)
                d = r.get("details", {}).get(k, "")
                c = fmt(v, panel.get("ratio")) if v is not None else (d or "not run")
                if v is not None and v == best:
                    c = f"**{c}**"
                if v is not None and d:
                    c += f" ({d})"
                cells.append(c)
            out.append(f"| {r['label']} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", nargs="?", default=str(ROOT / "docs" / "benchmarks.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets" / "bench"))
    ap.add_argument("--page", default=str(ROOT / "docs" / "benchmarks.md"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data = json.loads(Path(a.data).read_text(encoding="utf-8"))
    series = data["series"]
    out = Path(a.out)
    page = Path(a.page)
    text = page.read_text(encoding="utf-8") if page.exists() else None
    stale = []
    for chart in data["charts"]:
        for k in (k for p in chart["panels"] for k in p["series"]):
            if k not in series:
                sys.exit(f"{chart['name']}: series '{k}' is not in the data file's \"series\"")
        for theme in THEMES:
            f = out / f"{chart['name']}-{theme}.svg"
            svg = draw_chart(chart, series, data.get("meta", {}), theme)
            if a.check:
                if not f.exists() or f.read_text(encoding="utf-8") != svg:
                    stale.append(str(f))
            else:
                out.mkdir(parents=True, exist_ok=True)
                f.write_text(svg, encoding="utf-8", newline="\n")
        if text is not None:
            mark = re.compile(rf"(<!-- bench:{re.escape(chart['name'])} -->\n).*?(<!-- /bench:{re.escape(chart['name'])} -->)", re.S)
            if mark.search(text):
                text = mark.sub(lambda m: m.group(1) + table(chart, series) + m.group(2), text)
    if text is not None:
        if a.check:
            if page.read_text(encoding="utf-8") != text:
                stale.append(str(page))
        else:
            page.write_text(text, encoding="utf-8", newline="\n")
    if stale:
        print("out of date (run tools/bench_charts.py):\n  " + "\n  ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
