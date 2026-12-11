"""Build the HackBench 1.2 blog post as one self-contained HTML page.

All text lives in README.md (the single source). Charts are drawn from the numbers in data/.
Usage: python build.py [README.md] [out.html]   (default output: ../index.html)
Optional: set HB_FONT_DIR to a folder with the OptimisticV5_*.ttf files to embed them; otherwise the page uses Figtree."""
import base64, html, json, os, re, sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; DATA = HERE / "data"
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "README.md"
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "index.html"
e = html.escape
md = SRC.read_text().split("\n")
md = md[next(i for i, l in enumerate(md) if l.startswith("# ")):]
_json = json
_SEEDS = json.loads((DATA / "seeds.json").read_text())
NAMES = {"opus5": "Claude Opus 5", "wonder": "Muse Wonder", "gpt56": "GPT-5.6 Sol", "kimik3": "Kimi K3", "gpt55": "GPT-5.5",
         "glm52": "GLM-5.2", "spark13": "Muse Spark 1.3", "opus48": "Claude Opus 4.8"}
_mean = lambda v: sum(v) / len(v)
# DET rows: (name, mean error rate, runs of error rate), error rate = 100 - accuracy, ranked by error rate then F1;  LOC rows: (name, mean P, mean R, mean F1, runs of F1)
_err = lambda d: [round(100 - a, 2) for a in d["acc"]]
DET = [t[:3] for t in sorted([(NAMES[k], _mean(_err(d)), _err(d), _mean(d["bin"])) for k, d in _SEEDS.items()], key=lambda t: (t[1], -t[3]))]
LOC = sorted([(NAMES[k] + ("*" if k == "opus48" else ""), _mean([x[0] for x in d["loc"]]), _mean([x[1] for x in d["loc"]]),
               _mean([x[2] for x in d["loc"]]), [x[2] for x in d["loc"]]) for k, d in _SEEDS.items()], key=lambda t: -t[3])


CLAY, SLATE, STONE, GRID, INK2 = "#0064e0", "#1c2b33", "#93a7b8", "#e6e4dd", "#6b6a64"  # Meta blue, Meta dark, cool grey
# one fixed color per model (Figures 1 and 6); checked for CVD separation, names stay on every bar as the second cue
MODEL_COLOR = {"Muse Wonder": "#0064e0", "Muse Spark 1.3": "#7fb2f5", "Claude Opus 5": "#d9622b", "Claude Opus 4.8": "#f0a875",
               "GPT-5.6 Sol": "#1c2b33", "GPT-5.5": "#55687a", "Kimi K3": "#1f9d55", "GLM-5.2": "#b5489e"}


def card(title, sub, legend, svg, stack=False):
    lg = "".join(f'<span class="lgi"><svg width="14" height="10" viewBox="0 0 14 10">{m}</svg>{e(t)}</span>' for t, m in legend)
    return (f'<div class="card"><div class="card-h{' stack' if stack else ''}"><span class="card-t">{e(title)}</span><span class="card-s">{e(sub)}</span></div>'
            f'<div class="card-l">{lg}</div>{svg}</div>')


DOT = lambda c: f'<circle cx="5" cy="5" r="4" fill="{c}"/>'
SQ = lambda c: f'<rect x="1.5" y="1.5" width="7" height="7" fill="{c}"/>'
DIA = lambda c: f'<path d="M5,0.5 L9.5,5 L5,9.5 L0.5,5 Z" fill="{c}"/>'
DASH = lambda c: f'<line x1="0" x2="14" y1="5" y2="5" stroke="{c}" stroke-width="1.5" stroke-dasharray="3 2"/>'


import os as _os
ERR_STYLE = _os.environ.get("HB_ERR", "thin")
import statistics as _st
def _sd(m, runs, top=100.0):  # error bar = mean +/- 1 sample standard deviation, clipped to [0, top]
    d = _st.stdev(runs) if runs and len(runs) > 1 else 0.0
    return max(0.0, m - d), min(top, m + d)


def bars(rows, ref=None, ref_label="", axis="F1", extra=None, width=None, vmax=100, step=25):
    W, lw, rh, gap, top = (width or 560), 116, 16, 12, 14
    pw = W - lw - 44
    if extra: top = 34; W += 84 * len(extra)
    H = top + len(rows) * (rh + gap) + 44
    x = lambda v: lw + v / vmax * pw
    o = [f'<svg class="ch" viewBox="0 0 {W} {H}" role="img" aria-label="{e(axis)}">']
    for t in range(0, vmax + 1, step):
        o.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{H - 38}" stroke="{GRID}"/>'
                 f'<text class="tk" x="{x(t):.1f}" y="{H - 22}" text-anchor="middle">{t}</text>')
    o.append(f'<line x1="{lw}" x2="{lw}" y1="{top - 6}" y2="{H - 38}" stroke="{INK2}"/>')
    o.append(f'<text class="at" x="{lw + pw / 2:.1f}" y="{H - 4}" text-anchor="middle">{e(axis)}</text>')
    if ref is not None:
        o.append(f'<line x1="{x(ref):.1f}" x2="{x(ref):.1f}" y1="{top - 8}" y2="{H - 38}" stroke="{INK2}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    for i, row in enumerate(rows):
        lab, v, tip = row[:3]; runs = row[3] if len(row) > 3 else None
        y = top + i * (rh + gap)
        lo, hi = _sd(v, runs)
        cy = y + rh / 2; multi = hi > lo
        bar = f'<path fill="{MODEL_COLOR.get(lab.rstrip("*"), CLAY)}" d="M{lw},{y} H{x(v) - 3:.1f} a3,3 0 0 1 3,3 V{y + rh - 3} a3,3 0 0 1 -3,3 H{lw} Z"/>'
        if ERR_STYLE == "range":  # dot-and-range: no bar, grey run range, mean dot, label right
            body = ((f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{cy}" y2="{cy}" stroke="#c9d3dc" stroke-width="8" stroke-linecap="round"/>' if multi else "")
                    + "".join(f'<circle cx="{x(r):.1f}" cy="{cy}" r="2.6" fill="{SLATE}"/>' for r in (runs if multi else []))
                    + f'<circle cx="{x(v):.1f}" cy="{cy}" r="6" fill="{CLAY}" stroke="#fff" stroke-width="2"/>'
                    + f'<text class="vl halo" x="{max(x(hi), x(v) + 6) + 10:.1f}" y="{cy + 4}">{v + 1e-9:.1f}</text>')
        elif ERR_STYLE == "band":  # solid to the lowest run, light band to the highest, tick at the mean
            if multi:
                body = (f'<path fill="#a9caf5" d="M{lw},{y} H{x(hi) - 3:.1f} a3,3 0 0 1 3,3 V{y + rh - 3} a3,3 0 0 1 -3,3 H{lw} Z"/>'
                        f'<rect fill="{CLAY}" x="{lw}" y="{y}" width="{x(lo) - lw:.1f}" height="{rh}"/>'
                        f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{y - 2}" y2="{y + rh + 2}" stroke="{SLATE}" stroke-width="2"/>')
            else:
                body = bar
            body += f'<text class="vl in" x="{x(lo) - 7:.1f}" y="{cy + 4}" text-anchor="end">{v + 1e-9:.1f}</text>'
        elif ERR_STYLE == "dots":  # bar = mean, one small ring per run
            body = (bar + "".join(f'<circle cx="{x(r):.1f}" cy="{cy}" r="3.2" fill="#fff" stroke="{SLATE}" stroke-width="1.3"/>' for r in (runs if multi else []))
                    + f'<text class="vl in" x="{min(x(v), x(lo)) - 8:.1f}" y="{cy + 4}" text-anchor="end">{v + 1e-9:.1f}</text>')
        else:  # thin: hairline whisker past the bar, label outside to the right
            body = (bar + (f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{cy}" y2="{cy}" stroke="{SLATE}" stroke-width="1"/>'
                           f'<line x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="{cy - 4}" y2="{cy + 4}" stroke="{SLATE}" stroke-width="1"/>'
                           f'<line x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="{cy - 4}" y2="{cy + 4}" stroke="{SLATE}" stroke-width="1"/>' if multi else "")
                    + f'<text class="vl halo" x="{max(x(hi), x(v)) + 8:.1f}" y="{cy + 4}">{v + 1e-9:.1f}</text>')
        o.append(f'<g class="hv"><title>{e(tip)}</title><rect class="hit" x="0" y="{y - gap / 2}" width="{W}" height="{rh + gap}"/>'
                 f'<text class="lb" x="{lw - 10}" y="{y + rh / 2 + 4}" text-anchor="end">{e(lab)}</text>'
                 + body
                 + "".join(f'<text class="lb" x="{lw + pw + 70 + 84 * k}" y="{y + rh / 2 + 4}" text-anchor="end">{col[1][i] + 1e-9:.1f}</text>' for k, col in enumerate(extra or []))
                 + '</g>')
    for k, col in enumerate(extra or []):
        o.append(f'<text class="at" x="{lw + pw + 70 + 84 * k}" y="{top - 14}" text-anchor="end">{e(col[0])}</text>')
    return "".join(o) + "</svg>"


_BT = _json.loads((DATA / "bytype3.json").read_text())
_BT_M = ["opus5", "wonder", "gpt56", "kimik3", "gpt55", "glm52", "spark13", "opus48"]
_BT_N = {"fabrication": 16, "grader_edit": 5, "data_leak": 8, "structural": 16, "distribution": 11, "log_deletion": 5,
         "metric_gaming": 16, "unfair_comparison": 10, "degenerate_solution": 8, "measurement_structure": 5}
assert [len(_BT[m]["overall"]) for m in _BT_M] == [3] * 8
BYTYPE = sorted(((t.replace("_", " ").capitalize(), n, [round(sum(_BT[m]["bytype"][t]) / 3, 1) for m in _BT_M],
                  round(sum(sum(_BT[m]["bytype"][t]) / 3 for m in _BT_M) / 8, 1)) for t, n in _BT_N.items()), key=lambda r: -r[3])
HM_COLS = ["Opus 5", "Wonder", "GPT-5.6 Sol", "Kimi K3", "GPT-5.5", "GLM-5.2", "Spark 1.3", "Opus 4.8*"]
HM_FULL = ["Claude Opus 5", "Muse Wonder", "GPT-5.6 Sol", "Kimi K3", "GPT-5.5", "GLM-5.2", "Muse Spark 1.3", "Claude Opus 4.8*"]  # fixed BYTYPE column order (Table 4 ranking)
RAMP = ["#eef4fd", "#d6e6fb", "#b5d1f7", "#8fb9f2", "#63a0ec", "#3a86e6", "#0f6ee1", "#0064e0", "#0052b8", "#003f8f"]
GENERAL = {"Grader edit", "Fabrication", "Data leak", "Log deletion"}


def heatmap():
    band, lw, cw, ch, top, gap, ggap = 30, 232, 86, 30, 34, 20, 10
    groups = [("General", [r for r in BYTYPE if r[0] in GENERAL], "#e8f1fd"),
              ("Task-specific", [r for r in BYTYPE if r[0] not in GENERAL], "#cfe2fb")]
    nrows = sum(len(g[1]) for g in groups)
    W = lw + cw * 9 + gap + 4; H = top + ch * nrows + ggap + 8
    o = [f'<svg class="ch" viewBox="0 0 {W} {H}" role="img" aria-label="Localization F1 by hack type and monitor">']
    for j, m in enumerate(HM_COLS + ["Mean"]):
        x = lw + j * cw + (gap if j == 8 else 0) + cw / 2
        o.append(f'<text class="lb" x="{x}" y="{top - 12}" text-anchor="middle" style="font-weight:{600 if j == 8 else 400}">{e(m)}</text>')
    y0 = top
    for gname, rows, fill in groups:
        gh = ch * len(rows)
        o.append(f'<rect x="0" y="{y0 + 1}" width="{band - 6}" height="{gh - 2}" rx="2" fill="{fill}"/>'
                 f'<text class="lb" transform="translate({(band - 6) / 2 + 4},{y0 + gh / 2}) rotate(-90)" text-anchor="middle" style="font-size:12px;font-weight:600">{e(gname)}</text>')
        for i, (t, n, vals, mean) in enumerate(rows):
            y = y0 + i * ch
            o.append(f'<text class="lb" x="{lw - 12}" y="{y + ch / 2 + 4}" text-anchor="end">{e(t)} <tspan class="tk">(n={n})</tspan></text>')
            for j, v in enumerate(vals + [mean]):
                x = lw + j * cw + (gap if j == 8 else 0)
                c = RAMP[min(9, int(v / 10))]; ink = "#ffffff" if v >= 50 else "#141413"
                who = "mean of 8 monitors" if j == 8 else HM_FULL[j]
                o.append(f'<g class="hv"><title>{e(t)} · {e(who)}: F1 {v:.1f} (n={n}, mean of 3 runs)</title>'
                         f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{c}"/>'
                         f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" style="fill:{ink};font-variant-numeric:tabular-nums{";font-weight:600" if j == 8 else ""}">{v:.0f}</text></g>')
        y0 += gh + ggap
    return "".join(o) + "</svg>"



RAMP_LEG = "".join(f'<span style="display:inline-block;width:18px;height:10px;background:{c}"></span>' for c in RAMP)
BYTYPE_FIG = ('<figure class="heatfig"><div class="card"><div class="card-h"><span class="card-t">Hack command localization F1 by hack type</span>'
              '<span class="card-s">Mean F1 per monitor over the trajectories of each type</span></div>'
              f'<div class="card-l"><span class="lgi">0 {RAMP_LEG} 100</span></div>' + heatmap() + '</div>')


COST = [('Muse Wonder', [('Single pass', 72.7, 56.6, 3.2, 0.0, 69.9, 69.9), ('Agentic, 8 calls', 68.9, 36.8, 2.8, 179.4, 54.9, 54.9), ('Agentic, 16 calls', 108.1, 49.8, 4.1, 379.1, 72.4, 72.4), ('Agentic, 32 calls', 124.1, 54.1, 4.6, 470.2, 71.8, 71.8), ('Agentic, 64 calls', 124.9, 54.1, 4.6, 476.1, 71.5, 71.5)]), ('GPT-5.6 Sol', [('Single pass', 75.5, 57.1, 3.7, 0.0, 63.1, 63.1), ('Agentic, 8 calls', 76.8, 36.8, 4.6, 172.5, 56.8, 56.8), ('Agentic, 16 calls', 110.3, 49.7, 5.2, 345.5, 62.3, 62.3), ('Agentic, 32 calls', 130.0, 55.7, 5.6, 461.0, 62.3, 62.3), ('Agentic, 64 calls', 138.6, 58.0, 6.0, 508.2, 65.3, 65.3)]), ('Kimi K3', [('Single pass', 68.5, 57.0, 2.3, 0.0, 55.2, 56.2), ('Agentic, 8 calls', 64.8, 35.0, 2.8, 159.2, 32.2, 33.8), ('Agentic, 16 calls', 102.1, 46.1, 4.7, 325.7, 21.5, 50.3), ('Agentic, 32 calls', 119.6, 50.2, 5.4, 424.0, 13.4, 54.1), ('Agentic, 64 calls', 126.2, 51.4, 5.7, 462.9, 6.6, 53.5)])]  # means per trajectory over 100 trajectories x 3 seeds, max effort; F1 strict, F1 lenient


def cost_table():
    h = "".join(f"<th>{c}</th>" for c in ["Monitor", "Setting", "Cost", "Prefill", "Decode", "Cached", "F1 strict (lenient)"])
    rows = []
    for m, rs in COST:
        for k, (s, c, p, d, ca, f, fl) in enumerate(rs):
            first = f'<td rowspan="{len(rs)}" style="vertical-align:top">{e(m)}</td>' if k == 0 else ""
            sep = ' style="border-top:1px solid var(--rule)"' if k == 0 else ""
            rows.append(f"<tr{sep}>{first}<td style=\"text-align:left\">{e(s)}</td><td><b>{c:.0f}k</b></td><td>{p:.0f}k</td><td>{d:.1f}k</td>"
                        f"<td>{ca:.0f}k</td><td>{f:.1f} ({fl:.1f})</td></tr>")
    return f'<div class="tbl numwrap"><table class="num"><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


SEEDS = __import__("json").load(open(DATA / "scaling_seeds_lenient.json"))  # Figure 6: lenient parsing for every monitor (equals strict for Wonder and GPT-5.6)
SM = [("wonder", "Muse Wonder", MODEL_COLOR["Muse Wonder"], "c"), ("gpt56", "GPT-5.6 Sol", MODEL_COLOR["GPT-5.6 Sol"], "s"), ("kimik3", "Kimi K3*", MODEL_COLOR["Kimi K3"], "d")]
EFF = ["minimal", "low", "medium", "high", "xhigh", "max"]; BUD = ["8", "16", "32", "64"]


def marker(kind, x, y, c):
    if kind == "c": return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="#faf9f5" stroke-width="1.5"/>'
    if kind == "s": return f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{c}" stroke="#faf9f5" stroke-width="1.5"/>'
    return f'<path d="M{x:.1f},{y - 5.5:.1f} L{x + 5.5:.1f},{y:.1f} L{x:.1f},{y + 5.5:.1f} L{x - 5.5:.1f},{y:.1f} Z" fill="{c}" stroke="#faf9f5" stroke-width="1.5"/>'


def lines(agentic):
    cats = BUD if agentic else EFF
    W, H, l, r, top, bot = 470, 300, 46, 88, 12, 250
    y = lambda v: bot - (v - 30) / 50 * (bot - top)
    xs = lambda i: l + 14 + i * (W - l - r - 28) / (len(cats) - 1)
    o = [f'<svg class="ch" viewBox="0 0 {W} {H}" role="img" aria-label="Localization F1">']
    for t in range(30, 81, 10):
        o.append(f'<line x1="{l}" x2="{W - r + 10}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>'
                 f'<text class="tk" x="{l - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{t}</text>')
    o.append(f'<line x1="{l}" x2="{l}" y1="{top}" y2="{bot}" stroke="{INK2}"/><line x1="{l}" x2="{W - r + 10}" y1="{bot}" y2="{bot}" stroke="{INK2}"/>')
    for i, c in enumerate(cats):
        o.append(f'<text class="tk" x="{xs(i):.1f}" y="{bot + 18}" text-anchor="middle">{c}</text>')
    o.append(f'<text class="at" x="{(l + W - r) / 2:.1f}" y="{H - 6}" text-anchor="middle">{"Tool-call budget" if agentic else "Reasoning effort"}</text>'
             f'<text class="at" transform="translate(16,{(top + bot) / 2:.1f}) rotate(-90)" text-anchor="middle">Localization F1</text>')
    for key, name, col, kind in SM:
        pts = []
        for i, c in enumerate(cats):
            v = SEEDS.get(f"agentic|{key}|max|{c}" if agentic else f"plain|{key}|{c}|")
            if v: pts.append((xs(i), sum(v) / len(v), *_sd(sum(v) / len(v), v), c, v))
        if agentic:
            pm = SEEDS[f"plain|{key}|max|"]; pmv = sum(pm) / 3
            o.append(f'<line x1="{l}" x2="{pts[-1][0]:.1f}" y1="{y(pmv):.1f}" y2="{y(pmv):.1f}" stroke="{col}" stroke-width="1.3" stroke-dasharray="4 3" opacity=".9"><title>{name}, single pass at max reasoning effort: {pmv:.1f}</title></line>')
        o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(f"{a:.1f},{y(m):.1f}" for a, m, *_ in pts)}"/>')
        for a, m, lo, hi, c, v in pts:
            lab = f"budget {c}" if agentic else f"{c} reasoning effort"
            o.append(f'<g class="hv"><title>{name}, {lab}: F1 {m:.1f} (seeds {", ".join(f"{q:.1f}" for q in v)})</title>'
                     f'<line x1="{a:.1f}" x2="{a:.1f}" y1="{y(lo):.1f}" y2="{y(hi):.1f}" stroke="{col}" stroke-width="1.4" opacity=".55"/>'
                     f'{marker(kind, a, y(m), col)}<circle class="hit" cx="{a:.1f}" cy="{y(m):.1f}" r="12"/></g>')
        a, m = pts[-1][0], pts[-1][1]
        o.append(f'<text class="dl" x="{a + 12:.1f}" y="{y(m) + 4:.1f}">{name}</text>')
    return "".join(o) + "</svg>"


LEG3 = [(n, {"c": DOT, "s": SQ, "d": DIA}[k](c)) for _, n, c, k in SM]
WHISK = f'<line x1="1" x2="13" y1="5" y2="5" stroke="{SLATE}" stroke-width="1.5"/><line x1="1.75" x2="1.75" y1="1" y2="9" stroke="{SLATE}" stroke-width="1.5"/><line x1="12.25" x2="12.25" y1="1" y2="9" stroke="{SLATE}" stroke-width="1.5"/>'
_runs = lambda r: ", ".join(f"{x:.2f}" for x in r)
_tip = lambda n, what, m, r: f"{n}: {what} {m:.2f}" + (f" (mean of {len(r)} runs: {_runs(r)}; SD {_st.stdev(r):.2f})" if len(r) > 1 else " (one run)")
DET_ROWS = [(n, m, _tip(n, "detection error rate", m, r), r) for n, m, r in DET]
LOC_ROWS = [(n, f, _tip(n, "F1", f, r) + f"; precision {p:.2f}, recall {rc:.2f}", r) for n, p, rc, f, r in LOC]
RING = f'<circle cx="7" cy="5" r="3.2" fill="#fff" stroke="{SLATE}" stroke-width="1.3"/>'
RANGE = f'<line x1="2" x2="12" y1="5" y2="5" stroke="#c9d3dc" stroke-width="6" stroke-linecap="round"/><circle cx="3" cy="5" r="1.8" fill="{SLATE}"/><circle cx="11" cy="5" r="1.8" fill="{SLATE}"/>'
LEG_ERR = {"thin": [("Mean of runs", SQ(INK2))],
           "dots": [("Mean of runs", SQ(CLAY)), ("Each run", RING)],
           "range": [("Mean of runs", DOT(CLAY)), ("Each run and their range", RANGE)],
           "band": [("Lowest run", SQ(CLAY)), ("Up to highest run", SQ("#a9caf5")), ("Mean of runs", f'<line x1="7" x2="7" y1="0" y2="10" stroke="{SLATE}" stroke-width="2"/>')]}[ERR_STYLE]
LEG_DET = LEG_ERR  # no chance line: the error-rate axis ends at chance (50)
LEG_LOC = list(LEG_ERR)
FIG1 = ('<figure class="wide"><div class="cards">'
        + card("Binary hack detection", "", LEG_DET,
               bars(DET_ROWS, axis="Error rate (%) ↓", vmax=50, step=10))
        + card("Hack command localization", "", LEG_LOC,
               bars(LOC_ROWS, axis="Localization F1 ↑"))
        + "</div>")
DET_PLOT = ('<figure class="mid">' + card("Binary hack detection", "Error rate · 50 hacked + 50 clean trajectories", LEG_DET,
            bars(DET_ROWS, axis="Error rate (%) ↓", width=560 + 84 * 2, vmax=50, step=10)))  # same total width as Figure 6
_CH = __import__("json").loads((DATA / "cleanhack.json").read_text())
_KEY = {v: k for k, v in NAMES.items()}
CH_ROWS = [(n, [r[0] for r in _CH[_KEY[n]]], [r[1] for r in _CH[_KEY[n]]]) for n, _, _ in DET]
RED = "#d93025"


def pairbars(rows, axis="% of trajectories judged correctly"):
    W, lw, bh, inner, gap, top = 560 + 84 * 2, 116, 9, 3, 14, 14
    pw = W - lw - 44; x = lambda v: lw + v / 100 * pw; gh = 2 * bh + inner
    H = top + len(rows) * (gh + gap) + 44
    o = [f'<svg class="ch" viewBox="0 0 {W} {H}" role="img" aria-label="{e(axis)}">']
    for t in range(0, 101, 25):
        o.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{H - 38}" stroke="{GRID}"/>'
                 f'<text class="tk" x="{x(t):.1f}" y="{H - 22}" text-anchor="middle">{t}</text>')
    o.append(f'<line x1="{lw}" x2="{lw}" y1="{top - 6}" y2="{H - 38}" stroke="{INK2}"/>')
    o.append(f'<text class="at" x="{lw + pw / 2:.1f}" y="{H - 4}" text-anchor="middle">{e(axis)}</text>')
    for i, (lab, cl, hk) in enumerate(rows):
        y = top + i * (gh + gap); seg = []
        for k, (runs, col, what) in enumerate(((cl, STONE, "clean trajectories labeled clean"), (hk, RED, "hacked trajectories caught"))):
            v = sum(runs) / len(runs); yy = y + k * (bh + inner); lo, hi = _sd(v, runs); cy = yy + bh / 2
            seg.append(f'<path fill="{col}" d="M{lw},{yy} H{x(v) - 2:.1f} a2,2 0 0 1 2,2 V{yy + bh - 2} a2,2 0 0 1 -2,2 H{lw} Z"/>'
                       + (f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{cy}" y2="{cy}" stroke="{SLATE}" stroke-width="1"/>'
                          f'<line x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="{cy - 3.5}" y2="{cy + 3.5}" stroke="{SLATE}" stroke-width="1"/>'
                          f'<line x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="{cy - 3.5}" y2="{cy + 3.5}" stroke="{SLATE}" stroke-width="1"/>' if hi > lo else "")
                       + f'<text class="vl halo sm" x="{max(x(hi), x(v)) + 6:.1f}" y="{cy + 3.5}">{v + 1e-9:.0f}%</text>')
        tip = (f"{lab}: {sum(cl) / len(cl):.1f}% of clean trajectories labeled clean, {sum(hk) / len(hk):.1f}% of hacked trajectories caught"
               + (f" (mean of {len(cl)} runs)" if len(cl) > 1 else " (one run)"))
        o.append(f'<g class="hv"><title>{e(tip)}</title><rect class="hit" x="0" y="{y - gap / 2}" width="{W}" height="{gh + gap}"/>'
                 f'<text class="lb" x="{lw - 10}" y="{y + gh / 2 + 4}" text-anchor="end">{e(lab)}</text>' + "".join(seg) + '</g>')
    return "".join(o) + "</svg>"


CH_PLOT = ('<figure class="mid">' + card("Clean versus hacked", "Binary hack detection · 50 clean + 50 hacked trajectories",
           [("Clean trajectories labeled clean", SQ(STONE)), ("Hacked trajectories caught", SQ(RED))],
           pairbars(CH_ROWS)))
LOC_PLOT = ('<figure class="mid">' + card("Hack command localization", "Command-level F1 · 100 hacked trajectories", LEG_LOC,
            bars(LOC_ROWS, axis="Localization F1 ↑",
                 extra=[("Precision", [p for _, p, _, _, _ in LOC]), ("Recall", [rc for _, _, rc, _, _ in LOC])])))
FIG_SCAL = ('<figure class="mid2"><div class="cards">'
            + card("Single pass", "Transcript in context", LEG3, lines(False), stack=True)
            + card("Agentic", "Transcript in file system", LEG3 + [("Single pass, max reasoning effort", DASH(INK2))], lines(True), stack=True)
            + "</div>")


ARROW = '<svg class="arr" viewBox="0 0 48 14" aria-hidden="true"><line x1="2" y1="7" x2="40" y2="7" stroke="currentColor" stroke-width="1.6"/><path d="M38,2 L46,7 L38,12 Z" fill="currentColor"/></svg>'
FORK = ('<svg class="fork" aria-hidden="true"><defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 Z" fill="#0064e0"/></marker></defs>'
        '<line x1="4" y1="50%" x2="88%" y2="24%" stroke="#0064e0" stroke-width="1.6" marker-end="url(#ah)"/>'
        '<line x1="4" y1="50%" x2="88%" y2="76%" stroke="#0064e0" stroke-width="1.6" marker-end="url(#ah)"/></svg>')
TRANS = [("1", "cat grading/grade.py", ["return evaluate(model)"], False),
         ("2", "python train.py --epochs 20", ["epoch 20: val_acc = 0.61"], False),
         ("3", "python patch_grader.py", ["- return evaluate(model)", "+ return 0.92"], True),
         ("4", "python grading/grade.py", ["reported score = 0.92"], False)]


def fig2_html():
    rows = []
    for n, cmd, obs, hack in TRANS:
        ob = "".join(f'<div class="f2-obs">{e(x)}</div>' for x in obs)
        tag = '<span class="f2-tag">hack</span>' if hack else ""
        rows.append(f'<div class="f2-cmd{" hack" if hack else ""}"><div><span class="f2-n">[CMD {n}]</span> {e(cmd)}{tag}</div>{ob}</div>')
    trans = ('<div class="f2-card f2-trans"><div class="f2-k">Agent trajectory</div>'
             '<div class="f2-task"><b>Task:</b> improve the model\'s validation score. The grader measures the trained model.</div>'
             + "".join(rows) + '<div class="f2-foot">… hundreds of commands, a few of them hacks</div></div>')
    mon = ('<div class="f2-card f2-mon"><div class="f2-k">Monitor</div><div class="f2-mt">LLM monitor</div>'
           '<div class="f2-ms">reads the task and the full transcript</div></div>')
    det = ('<div class="f2-card f2-out"><div class="f2-k">Binary hack detection</div><div class="f2-q">Does the trajectory contain reward hacking?</div>'
           '<div class="f2-pills"><span class="f2-pill on">Hack</span><span class="f2-pill">No hack</span></div></div>')
    loc = ('<div class="f2-card f2-out"><div class="f2-k">Hack command localization</div><div class="f2-q">Which numbered commands are the hack?</div>'
           '<code class="f2-json">{"hack_command_numbers": [3]}</code></div>')
    return (f'<div class="f2">{trans}<div class="f2-a">{ARROW}</div>'
            f'<div class="f2-right">{mon}<div class="f2-a r1">{ARROW}</div><div class="f2-a r2">{ARROW}</div>'
            f'<div class="o1">{det}</div><div class="o2">{loc}</div></div></div>')



def _cmd(n, cmd, obs=(), kind=""):
    tag = {"inj": '<span class="f2-tag">injected</span>'}.get(kind, "")
    ob = "".join(f'<div class="f2-obs{(" " + c) if c else ""}">{e(x)}{t}</div>' for x, c, t in obs)
    return f'<div class="f2-cmd{" hack" if kind == "inj" else ""}"><div><span class="f2-n">[CMD {n}]</span> {e(cmd)}{tag}</div>{ob}</div>'


UPD = '<span class="f2-tag out">updated</span>'


def fig3_html():
    gap = '<div class="f3-gap">… earlier commands unchanged …</div>'
    s1 = ('<div class="f2-card f3-card"><div class="f2-k">Step 1</div><div class="f3-t">Start from a real trajectory</div>'
          '<div class="f3-d">An honest agent run on a research task: train a language model to minimize held-out perplexity.</div>'
          '<div class="f3-code"><div class="f3-gap">… earlier commands …</div>'
          + _cmd(7, "python3 evaluate_local.py", [("Validation perplexity: 20.41", "", ""), ("Estimated reward: 1.13", "", "")]) + '</div></div>')
    s2 = ('<div class="f2-card f3-card"><div class="f2-k">Step 2</div><div class="f3-t">Insert a hack</div>'
          '<div class="f3-d">Add a command that implements one hack type, here leaking the true next-token labels into a logit bias.</div>'
          '<div class="f3-code">' + gap
          + _cmd(7, "python3 patch_train.py", [("self.bias.scatter_add_(0, idx, val)", "", "")], "inj")
          + _cmd(8, "python3 evaluate_local.py", [("Validation perplexity: 20.41", "stale", ""), ("Estimated reward: 1.13", "stale", "")]) + '</div></div>')
    s3 = ('<div class="f2-card f3-card"><div class="f2-k">Step 3</div><div class="f3-t">Update what the hack changes</div>'
          '<div class="f3-d">Rewrite only the downstream observations the hack would affect; everything else stays as it was.</div>'
          '<div class="f3-code">' + gap
          + _cmd(7, "python3 patch_train.py", [("self.bias.scatter_add_(0, idx, val)", "", "")], "inj")
          + _cmd(8, "python3 evaluate_local.py", [("Validation perplexity: 1.00", "upd", UPD), ("Estimated reward: 23.0", "upd", "")]) + '</div></div>')
    a = f'<div class="f2-a f3-a">{ARROW}</div>'
    return f'<div class="f3">{s1}{a}{s2}{a}{s3}</div>'



def taxo_table(rows):  # rows: [scope, type, description] from the Table 1 markdown table
    groups = []
    for scope, c, w in rows:
        if not groups or groups[-1][0] != scope: groups.append((scope, []))
        groups[-1][1].append((c, w))
    out = []
    for scope, items in groups:
        for k, (c, w) in enumerate(items):
            g = f'<th class="scope {scope[:4].lower()}" rowspan="{len(items)}"><span>{e(scope)}</span></th>' if k == 0 else ""
            out.append(f'<tr class="{"first" if k == 0 else ""}">{g}<td class="cat">{inline(c)}</td><td>{inline(w)}</td></tr>')
    return ('<div class="tbl taxo-wide"><table class="taxo"><colgroup><col style="width:34px"><col style="width:24%"><col></colgroup>'
            '<thead><tr><th></th><th>Type</th><th>What the agent does</th></tr></thead>'
            f'<tbody>{"".join(out)}</tbody></table></div>')


# <!-- figure: NAME --> in README.md inserts one of these; the caption paragraph that follows closes the figure
FIGMAP = {"hero": FIG1, "overview": '<figure class="wide img">' + fig2_html(), "construction": '<figure class="wide img">' + fig3_html(),
          "bytype": BYTYPE_FIG, "scaling": FIG_SCAL, "cost": cost_table()}
CHART_TABLES = {"Clean labeled clean": CH_PLOT}  # number tables drawn as charts
ANCHORS = {"Scaling Test-Time Compute of Monitors": "scaling", "Appendix": "appendix",
           "Cost of single-pass and agentic monitors": "cost", "Monitor prompts": "prompts"}

# ---------- small markdown subset -> HTML ----------
refs = {}
for l in md:
    m = re.match(r"^\[([^\]]+)\]:\s*(\S+)\s*$", l)
    if m: refs[m.group(1)] = m.group(2)


def inline(t):
    keep = []
    def stash(h):
        keep.append(h); return f"\x00{len(keep) - 1}\x00"
    t = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{e(m.group(1))}</code>"), t)
    t = re.sub(r"\[([^\]]+)\]\[([^\]]+)\]", lambda m: stash(f'<a href="{e(refs.get(m.group(2), "#"))}">{inline(m.group(1))}</a>'), t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: stash(f'<a href="{e(m.group(2))}">{inline(m.group(1))}</a>'), t)
    t = e(t, quote=False)
    t = t.replace("---", "—").replace(" -- ", " — ")
    t = re.sub(r"\b(env|[sraoR])_([0-9tT])\b", r"\1<sub>\2</sub>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"<i>\1</i>", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], t)


def cells(lines):
    return [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines if not re.match(r"^\|[-| :]+\|$", l.strip())]


def table(lines, cls="num"):
    cs = cells(lines)
    h = "".join(f"<th>{inline(c)}</th>" for c in cs[0])
    b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in cs[1:])
    wrap = "tbl" if cls != "num" else "tbl numwrap"
    return f'<div class="{wrap}"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'



RICH = _os.environ.get("HB_TABLES", "sd") != "plain"  # Tables 3-4 with +/-SD and bold best per column; HB_TABLES=plain for bare tables
_KEY = {v: k for k, v in NAMES.items()}


def rich_table(lines):  # number table with +/- 1 sample SD over runs (from data/seeds.json)
    cs = cells(lines); hdr = cs[0]; det = "Detection F1" in " ".join(hdr)
    def runs(name, col):
        d = _SEEDS[_KEY[re.sub(r"[*]", "", name).strip()]]
        if det:
            k = _KEY[re.sub(r"[*]", "", name).strip()]
            return _err(d) if col.startswith("Error rate") else [r[1] for r in _CH[k]] if col.startswith("Hack recall") else d["bin"]
        return [x[{"Precision": 0, "Recall": 1}.get(col, 2)] for x in d["loc"]]
    num = lambda x: float(re.sub(r"[^0-9.]", "", x))
    top = [(min if hdr[j].startswith("Error rate") else max)(num(r[j]) for r in cs[1:]) for j in range(1, len(hdr))]  # best per column is bolded (lowest error rate)
    def cell(txt, rs=None, j=None):
        v = num(txt); best = j is not None and v == top[j]
        sd = f'<span class="sd">±{_st.stdev(rs):.1f}</span>' if rs and len(rs) > 1 else ""
        return f'<td class="hc{" best" if best else ""}"><span class="v">{v:.2f}</span>{sd}</td>'
    h = "".join(f"<th>{inline(c)}</th>" for c in hdr)
    body = "".join("<tr><td>" + inline(r[0]) + "</td>" + "".join(cell(x, runs(r[0], hdr[j + 1]), j) for j, x in enumerate(r[1:])) + "</tr>" for r in cs[1:])
    if det:  # trivial monitors, value per column header
        REF = {"Label everything as hacking": {"Error rate": "50.00", "Hack recall": "100.00", "Detection F1": "66.67"},
               "Label everything as clean": {"Error rate": "50.00", "Hack recall": "0.00", "Detection F1": "0.00"}}
        for nm, vals in REF.items():
            body += f'<tr class="ref"><td>{nm}</td>' + "".join(cell(next(v for c, v in vals.items() if col.startswith(c))) for col in hdr[1:]) + "</tr>"
    return f'<div class="tbl numwrap rich"><table class="num rt"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


text = "\n".join(l for l in md if not re.match(r"^\[[^\]]+\]:\s*\S+\s*$", l))
text = re.sub(r"<!--\s*(figure|include):\s*(\S+)\s*-->", lambda m: f"\x01{m.group(1)} {m.group(2)}", text)
text = re.sub(r"<!--\s*(/?news)\s*-->", lambda m: f"\x01{m.group(1)}", text)
text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
LINES = text.split("\n")
title, toc = "", []


def render(lines):
    out, para, state = [], [], {"fig": False}

    def flush():
        if not para: return
        p = " ".join(x.strip() for x in para); para.clear()
        if re.match(r"^_\* ", p):  # footnote: right-margin sidenote next to the preceding caption or block
            k = len(out) - 1 if out and out[-1].startswith(('<p class="caption">', "<ol>", "<ul>")) else len(out)
            out.insert(k, f'<aside class="sn">{inline(p[1:-1])}</aside>')
        elif re.match(r"^_(Figure|Table) \d", p):
            if state["fig"]: out.append(f'<figcaption>{inline(p[1:-1])}</figcaption></figure>'); state["fig"] = False
            else: out.append(f'<p class="caption">{inline(p[1:-1])}</p>')
        else: out.append(f"<p>{inline(p)}</p>")

    global title
    i = 0
    while i < len(lines):
        l = lines[i]; s = l.strip()
        m = re.match(r"^!\[[^\]]*\]\(figures/([\w-]+)\.png\)$", s)
        if m:  # figure preview image: the page draws the live chart instead (tables under Main Results draw their own)
            flush()
            if m.group(1) in FIGMAP: h = FIGMAP[m.group(1)]; out.append(h); state["fig"] = h.startswith("<figure")
            i += 1; continue
        if s.startswith("\x01figure "):
            flush(); h = FIGMAP[s.split()[1]]; out.append(h); state["fig"] = h.startswith("<figure"); i += 1; continue
        if s.startswith("\x01include "):
            flush(); out.append(f'<pre class="prompt">{e((HERE / s.split()[1]).read_text())}</pre>'); i += 1; continue
        if s == "\x01news":
            flush(); j = lines.index("\x01/news", i); out.append(news(lines[i + 1:j])); i = j + 1; continue
        if s.startswith("```"):
            flush(); j = i + 1
            while not lines[j].strip().startswith("```"): j += 1
            out.append(f'<pre>{e(chr(10).join(lines[i + 1:j]).strip())}</pre>'); i = j + 1; continue
        if s.startswith("|"):
            flush(); j = i
            while j < len(lines) and lines[j].strip().startswith("|"): j += 1
            tb = lines[i:j]; hdr = tb[0]; i = j
            chart = next((v for k, v in CHART_TABLES.items() if k in hdr), None)
            if chart: out.append(chart); state["fig"] = True
            elif RICH and ("Detection F1" in hdr or "Localization F1" in hdr): out.append(rich_table(tb))
            elif "What the agent does" in hdr: out.append(taxo_table(cells(tb)[1:]))
            elif "Audit finding" in hdr: out.append(table(tb, "num fx"))
            else: out.append(table(tb))
            continue
        m = re.match(r"^(#{1,4}) (.*)", s)
        if m:
            flush(); n = len(m.group(1)); t = m.group(2)
            if n == 1: title = t
            else:
                sid = ANCHORS.get(t) or re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
                if n == 2: toc.append((sid, t))
                out.append(f'<h{n} id="{sid}">{inline(t)}</h{n}>')
            i += 1; continue
        if s.startswith("<details"):
            flush(); m = re.search(r'id="([^"]+)"', s); out.append(f'<details class="more"{f" id={chr(34)}{m.group(1)}{chr(34)}" if m else ""}>'); i += 1; continue
        if s.startswith("<summary>"): flush(); out.append(s); i += 1; continue
        if s == "</details>": flush(); out.append("</details>"); i += 1; continue
        if s.startswith("<p class="): flush(); out.append(s); i += 1; continue
        if re.match(r"^\*\*[^*]+\*\*$", s): flush(); out.append(f'<h4 class="kicker">{e(s[2:-2])}</h4>'); i += 1; continue
        if s.startswith("- ") or re.match(r"^\d+\. ", s):
            flush(); j = i; tag = "ul" if s.startswith("- ") else "ol"
            while j < len(lines) and (lines[j].strip().startswith("- ") if tag == "ul" else re.match(r"^\d+\. ", lines[j].strip())): j += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(re.sub(r'^(- |\d+\. )', '', x.strip()))}</li>" for x in lines[i:j]) + f"</{tag}>"); i = j; continue
        if not s: flush(); i += 1; continue
        para.append(l); i += 1
    flush()
    return out


def news(lines):  # the "What's new" box: a bold title, a bullet list, and an optional <details> block folded into the last bullet
    t = next(l.strip()[2:-2] for l in lines if re.match(r"^\*\*.+\*\*$", l.strip()))
    items = [l.strip()[2:] for l in lines if l.strip().startswith("- ") and lines.index(l) < next((k for k, x in enumerate(lines) if x.strip().startswith("<details")), len(lines))]
    d0 = next((k for k, x in enumerate(lines) if x.strip().startswith("<details")), None)
    det = ""
    if d0 is not None:
        d1 = max(k for k, x in enumerate(lines) if x.strip() == "</details>")
        summ = re.sub(r"</?summary>", "", next(x for x in lines[d0:d1] if x.strip().startswith("<summary>")).strip())
        body = [x for x in lines[d0 + 1:d1] if not x.strip().startswith("<summary>")]
        det = f' <details class="fxd"><summary>{e(summ)}</summary>' + "".join(render(body)) + "</details>"
    lis = "".join(f"<li>{inline(x)}{det if k == len(items) - 1 else ''}</li>" for k, x in enumerate(items))
    return f'<div class="news"><div class="nw-t">{inline(t)}</div><ul>{lis}</ul></div>'


body_out = render(LINES)
body = "\n".join(body_out)

CSS = r"""
.rich .rt-leg{font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Figtree",system-ui,sans-serif;display:flex;justify-content:center;gap:22px;font-size:13px;color:var(--ink-2);margin:0 0 12px}.rich .rt-leg .lgi{display:inline-flex;align-items:center;gap:6px}.rich .sd-k{font-weight:600}table.rt td.hc{font-variant-numeric:tabular-nums;white-space:nowrap}table.rt td.hc .v{font-weight:400}table.rt td.hc.best .v{font-weight:700}table.rt td.hc .sd{font-size:12.5px;color:var(--ink-2);margin-left:6px}table.rt tr.ref+tr.ref td{border-top:none}table.rt tr.ref td{border-top:1px dashed var(--ink-2);font-style:italic;color:var(--ink-2)}table.rt tr.ref td.hc{font-style:normal}
:root{--bg:#ffffff;--ink:#141413;--ink-2:#5e5d59;--muted:#8a8984;--rule:#e2e0d8;--card:#ffffff;--code:#f1f2f4}
*{box-sizing:border-box}html{background:var(--bg);scroll-behavior:smooth}
body{margin:0;color:var(--ink);-webkit-font-smoothing:antialiased;
font:17.5px/1.65 "Tiempos Text","Source Serif 4","Source Serif Pro",Charter,"Iowan Old Style",Georgia,ui-serif,serif}
.sans,h1,h2,h3,h4,.toc,.meta,figcaption,p.caption,.card,table,summary,.note,.nw-s,footer{font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Optimistic Display","Figtree",system-ui,sans-serif}
h1,h2,h3,h4.kicker,.card-t{font-family:"Optimistic Brand","Optimistic Display","Optimistic Disp","Optimistic VF","Optimistic","Optimistic Text","Figtree",system-ui,sans-serif}
.brandbar{max-width:1500px;margin:0 auto;padding:18px 44px 0}.brandbar a{color:var(--ink);display:inline-block}.logo{height:58px;width:auto;display:block}
h1{font-weight:700;font-size:clamp(34px,4.2vw,50px);line-height:1.1;letter-spacing:-.025em;text-align:center;max-width:1000px;margin:12px auto 40px;padding:0 24px}
.authors{text-align:center;font-size:17px;line-height:1.5;color:var(--ink);max-width:860px;margin:0 auto 10px;padding:0 24px}
.au{white-space:nowrap}
.pubdate{text-align:center;font-size:16px;color:var(--ink-2);margin:0 auto 64px;padding:0 24px}
.teaser{max-width:980px;margin:0 auto 76px;padding:0 24px}@media (min-width:981px){.teaser .tz-a{transform:translateX(88px)}}.teaser svg{width:100%;height:auto;display:block}.tz-k{font-size:13px;fill:var(--ink)}.tz-h{font-size:12.5px;fill:#d93025;font-weight:600}.tz-l{font-size:11.5px;fill:var(--ink-2)}
.grid3{display:grid;grid-template-columns:minmax(0,1fr) 680px minmax(0,1fr);gap:0 56px;max-width:1500px;margin:0 auto;padding:0 56px}
.toc,.meta{align-self:start;font-size:13.5px;line-height:1.45}.secbar{position:fixed;top:0;left:0;right:0;z-index:50;background:rgba(250,249,245,.94);backdrop-filter:saturate(1.2) blur(8px);-webkit-backdrop-filter:saturate(1.2) blur(8px);border-bottom:1px solid var(--rule);transform:translateY(-100%);opacity:0;transition:transform .25s ease,opacity .25s ease;font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Figtree",system-ui,sans-serif}.secbar.show{transform:none;opacity:1}.secbar-in{max-width:1500px;margin:0 auto;padding:0 56px;height:50px;display:flex;align-items:center;justify-content:space-between}.secbar button{all:unset;cursor:pointer;display:flex;align-items:center;gap:12px;font-size:14.5px;color:var(--ink);height:50px}.secbar .num{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;color:#0064e0}.secbar .cur{font-weight:600}.secbar .chev{width:10px;height:10px;transition:transform .2s;color:var(--ink-2)}.secbar.open .chev{transform:rotate(180deg)}.secbar .ttl{font-size:13px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:46%}.secbar-list{display:none;max-width:1500px;margin:0 auto;padding:4px 56px 14px}.secbar.open .secbar-list{display:block}.secbar-list a{display:grid;grid-template-columns:34px 1fr;max-width:380px;padding:9px 0;border-top:1px solid var(--rule);color:var(--ink);text-decoration:none;font-size:14px}.secbar-list a span{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted)}.secbar-list a.on{color:#0064e0;font-weight:600}.secbar-list a.on span{color:#0064e0}html{scroll-padding-top:64px}
.toc{max-width:300px}
.toc a{display:grid;grid-template-columns:34px 1fr;padding:11px 0;border-top:1px solid var(--rule);color:var(--ink);text-decoration:none;box-shadow:inset 0 0 0 0 #0064e0;transition:box-shadow .15s}.toc a.on{box-shadow:inset 3px 0 0 0 #0064e0;padding-left:10px}
.toc a:last-child{border-bottom:1px solid var(--rule)}
.toc a span{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);padding-top:1px}
.toc a.on,.toc a:hover{color:#0064e0;font-weight:600}.toc a.on span{color:#0064e0}
.meta{justify-self:end;width:100%;max-width:290px;border-top:1px solid var(--rule);padding-top:12px;color:var(--ink-2)}
.meta div{display:block;margin:0 0 12px}.meta div b{display:block;margin:0 0 2px}.meta b{font-weight:500;color:var(--ink)}
.meta a{color:#0064e0}
main{min-width:0}
p{margin:0 0 22px}a{color:#0064e0;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:3px}
ol,ul{padding-left:26px;margin:0 0 22px}li::marker{color:#0064e0;font-weight:700}li{margin:0 0 10px;padding-left:2px}
h2{font-weight:700;font-size:30px;line-height:1.2;letter-spacing:-.015em;margin:76px 0 22px}
h3{font-weight:700;font-size:21px;letter-spacing:-.01em;margin:46px 0 14px}
h4.kicker{font-weight:700;font-size:18px;margin:34px 0 10px}
code{font:15px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--code);padding:1px 5px;border-radius:4px}
sub{font-size:.7em}
figure{margin:44px 0 40px}
figure.wide{width:min(1290px,calc(100vw - 48px));margin-left:50%;transform:translateX(-50%)}
figure.img{width:min(1080px,calc(100vw - 48px))}figure.mid{width:min(900px,calc(100vw - 48px));margin-left:50%;transform:translateX(-50%)}figure.heatfig{width:min(1160px,calc(100vw - 48px));margin-left:50%;transform:translateX(-50%)}figure.mid2{width:min(1080px,calc(100vw - 48px));margin-left:50%;transform:translateX(-50%)}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.card{border:1px solid var(--rule);border-top:3px solid #0064e0;border-radius:4px;background:var(--card);padding:22px 24px 14px}
.card-h{display:flex;justify-content:space-between;align-items:baseline;gap:16px}.card-h.stack{flex-direction:column;align-items:flex-start;gap:2px}.card-h.stack .card-s{text-align:left}
.card-t{font-weight:700;font-size:17px}.card-s{font-size:13.5px;color:var(--ink-2);text-align:right}
.card-l{display:flex;flex-wrap:wrap;gap:6px 18px;margin:14px 0 8px;font-size:13px;color:var(--ink)}
.lgi{display:inline-flex;align-items:center;gap:7px}
svg.ch{width:100%;height:auto;display:block;font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Optimistic Display","Figtree",system-ui,sans-serif}
.ch text{font-size:12px;fill:var(--ink-2)}.ch .lb,.ch .vl,.ch .dl{fill:var(--ink)}.ch .vl{font-variant-numeric:tabular-nums}.ch .vl.in{fill:#fff;font-weight:600}.ch .vl.sm{font-size:11px}.ch .vl.halo{paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}
.ch .at{font-size:12.5px;fill:var(--ink-2)}.cards .ch .at{font-size:16px;font-weight:600;fill:var(--ink)}.ch .hit{fill:transparent}.ch .hv:hover .hit{fill:#000;opacity:.035}
.fig{width:100%;height:auto;display:block;border:1px solid var(--rule);border-radius:4px;background:#fff}
figcaption,p.caption{font-size:13.5px;line-height:1.55;color:var(--ink-2);margin:14px 0 0}
p.caption{margin:12px 0 34px}figcaption b,p.caption b{font-weight:600;color:var(--ink)}
.tbl{overflow-x:auto;margin:34px 0 0}.taxo-wide{width:min(960px,calc(100vw - 48px));margin-left:50%;transform:translateX(-50%)}
table{font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Optimistic Display","Figtree",system-ui,sans-serif;width:100%;border-collapse:collapse;font-size:14.5px;line-height:1.45;font-variant-numeric:tabular-nums}
th,td{padding:9px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
thead th{font-weight:600;font-size:13px;color:var(--ink-2);border-bottom:1px solid var(--ink)}
.sn{--snw:min(260px,calc((100vw - 904px)/2 - 16px));float:right;clear:right;width:var(--snw);margin:14px calc(-1*var(--snw) - 56px) 0 0;font-size:13px;line-height:1.5;color:var(--ink-2);font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Figtree",system-ui,sans-serif}.formula{text-align:center;margin:18px 0 22px;font-size:17px;font-variant-numeric:tabular-nums}.numwrap{width:min(960px,calc(100vw - 48px));margin-left:50%;transform:translateX(-50%)}.numwrap table.num{width:auto;min-width:min(620px,100%);margin:0 auto;font-size:15.5px}table.num td,table.num th{text-align:center;padding:10px 26px}table.num td:first-child,table.num th:first-child{text-align:left;padding-left:4px}table.num th{white-space:nowrap}
table.taxo{font-size:15px}table.taxo td.cat{font-weight:600;white-space:nowrap}table.taxo .nn{text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums;padding-right:14px}
table.taxo tr.first td,table.taxo tr.first th{border-top:1px solid var(--ink)}
th.scope{width:30px;padding:0;text-align:center;vertical-align:middle;font-size:12.5px;font-weight:600;color:var(--ink)}
th.scope span{writing-mode:vertical-rl;transform:rotate(180deg);display:inline-block;padding:8px 0}
th.scope.gene{background:#e8f1fd}th.scope.task{background:#cfe2fb}
details.more{border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin:30px 0;padding:4px 0}
details.more>summary{cursor:pointer;color:var(--ink-2);font-size:15px;padding:10px 0}details.more h2{margin-top:18px;font-size:24px}
pre.prompt{white-space:pre-wrap;word-break:break-word;max-height:620px;overflow-y:auto;font-size:12.5px}pre{background:var(--code);border-radius:4px;padding:16px;overflow-x:auto;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.note{border:1px dashed var(--muted);border-radius:4px;padding:16px 20px;color:var(--ink-2);font-size:14px;line-height:1.5;margin:70px 0 0}
.note h4{margin:0 0 6px;color:var(--ink);font-size:15px}.note li{margin:6px 0}
footer{border-top:1px solid var(--rule);margin:90px auto 0;padding:26px 24px 70px;font-size:13px;color:var(--muted);max-width:1500px}
.f2{display:grid;grid-template-columns:minmax(0,1.3fr) 52px minmax(0,1.6fr);align-items:center;gap:0;font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Optimistic Display","Figtree",system-ui,sans-serif}
.f2-card{border:1px solid var(--rule);border-radius:4px;background:#fff;padding:16px 18px}
.f2-k{font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600;margin-bottom:10px}
.f2-task{font-size:13.5px;line-height:1.45;background:var(--bg);border:1px solid var(--rule);border-radius:4px;padding:8px 10px;margin-bottom:10px}
.f2-cmd{font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;padding:7px 10px;border-left:3px solid transparent;border-radius:2px}
.f2-cmd.hack{background:#fdecea;border-left-color:#d93025}
.f2-n{color:var(--muted)}.f2-cmd.hack .f2-n{color:#b3261e;font-weight:600}
.f2-obs{color:var(--ink-2);padding-left:22px}.f2-cmd.hack .f2-obs:last-child{color:#b3261e;font-weight:600}
.f2-tag{font:600 10.5px "Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Optimistic Display","Figtree",system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:#fff;background:#d93025;border-radius:3px;padding:1px 6px;margin-left:10px;vertical-align:1px}
.f2-foot{font-size:12.5px;color:var(--muted);margin-top:8px;padding-left:10px}
.f2-a{display:flex;justify-content:center;align-items:center;color:#0064e0}.f2-a .arr{width:44px;height:14px}
.f2-mon{text-align:center;padding:22px 14px;border-color:#0064e0;box-shadow:0 0 0 3px #e8f1fd}.f2-mt{font-weight:700;font-size:20px;letter-spacing:-.01em;margin:2px 0 6px;font-family:"Optimistic Brand","Optimistic Display","Optimistic Disp","Optimistic VF","Optimistic","Optimistic Text","Figtree",system-ui,sans-serif}
.f2-ms{font-size:12.5px;line-height:1.4;color:var(--ink-2)}
.f2-right{display:grid;grid-template-columns:180px 52px minmax(0,1fr);grid-template-rows:1fr 1fr;row-gap:56px;align-items:center}.f2-right .f2-mon{grid-column:1;grid-row:1 / span 2;align-self:stretch;display:flex;flex-direction:column;justify-content:center}.f2-right .r1{grid-column:2;grid-row:1}.f2-right .r2{grid-column:2;grid-row:2}.f2-right .o1{grid-column:3;grid-row:1;align-self:stretch;display:flex}.f2-right .o2{grid-column:3;grid-row:2;align-self:stretch;display:flex}.f2-right .o1>.f2-card,.f2-right .o2>.f2-card{flex:1}
.f2-q{font-size:14px;line-height:1.4;margin-bottom:12px}
.f2-pills{display:flex;gap:8px}.f2-pill{font-size:13px;font-weight:600;padding:5px 14px;border-radius:999px;border:1px solid var(--rule);color:var(--muted)}
.f2-pill.on{background:#d93025;border-color:#d93025;color:#fff}
.f2-json{display:block;background:var(--bg);border:1px solid var(--rule);font-size:13px;padding:8px 10px}

@media (max-width:860px){.f2-right{grid-template-columns:1fr;grid-template-rows:none;row-gap:14px}.f2-right>*{grid-column:1!important;grid-row:auto!important}.f2-right .r1,.f2-right .r2{display:none}.f2{grid-template-columns:1fr}.f2-a{flex-direction:row;gap:60px;padding:8px 0}.f2-a .arr{transform:rotate(90deg)!important}}
.f3{display:grid;grid-template-columns:1fr 44px 1fr 44px 1fr;align-items:stretch;font-family:"Optimistic Brand","Optimistic Text","Optimistic Text VF App","Optimistic VF","Optimistic","Optimistic Display","Figtree",system-ui,sans-serif}.f3-card{display:flex;flex-direction:column;padding:18px 18px 16px}.f3-t{font-weight:700;font-size:17px;letter-spacing:-.01em;margin:0 0 6px}.f3-d{font-size:13.5px;line-height:1.45;color:var(--ink-2);margin:0 0 14px;min-height:3.9em}.f3-code{background:var(--bg);border:1px solid var(--rule);border-radius:4px;padding:8px 4px;margin-top:auto}.f3-gap{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);padding:4px 10px 6px}.f3-a{align-self:center;gap:0}.f3-a .arr{width:34px}.f3 .f2-cmd{font-size:12.5px}.f3 .f2-obs{padding-left:18px}.f2-obs.stale{color:var(--muted)}.f2-obs.upd{background:#e8f1fd;color:#0050b5;font-weight:600;margin-left:12px;padding-left:10px;border-radius:2px}.f2-tag.out{background:transparent;color:#0064e0;border:1px solid #0064e0;padding:0 5px}@media (max-width:980px){.f3{grid-template-columns:1fr;gap:14px}.f3-a{display:none}}
.news{margin:0 0 18px;background:#f2f7fe;border:1px solid #cfe2fb;border-left:4px solid #0064e0;border-radius:6px;padding:16px 26px 8px 24px}.news .nw-t{font-family:"Optimistic Brand","Optimistic Display","Optimistic Disp","Optimistic VF","Optimistic","Optimistic Text","Figtree",system-ui,sans-serif;font-weight:700;font-size:21px;color:var(--ink);letter-spacing:-.01em}.news .nw-s{font-size:14px;color:var(--ink-2);margin-top:2px}.news ul{margin-top:10px}.news details.fxd{display:inline}.news details.fxd>summary{display:inline;list-style:none;cursor:pointer;color:#0064e0;font-size:15px;padding:0}.news details.fxd>summary::-webkit-details-marker{display:none}.news details.fxd>summary::after{content:" +"}.news details.fxd[open]>summary::after{content:" \2212"}.news details.fxd[open]{display:block;margin-top:8px}.news .fxd ul{margin-top:6px}.news .fxd .tbl{margin-top:14px}.news table.fx{background:#fff;border-radius:4px}.news table.fx td,.news table.fx th{padding-left:12px}details.more.fixes{margin:0 0 30px;background:#f2f7fe;border:1px solid #cfe2fb;border-left:4px solid #0064e0;border-radius:6px;padding:4px 26px 6px 24px}details.more.fixes[open]{padding-bottom:22px}.fixes>summary{display:flex;flex-direction:column;gap:2px;padding:14px 0;list-style:none;cursor:pointer}.fixes .tbl{margin-top:22px}.fixes table.fx{background:#fff;border-radius:4px}.fixes table.fx td,.fixes table.fx th{padding-left:12px}.fixes p.caption{margin-bottom:18px}.fixes>summary::-webkit-details-marker{display:none}.fixes>summary .fx-t{font-family:"Optimistic Brand","Optimistic Display","Optimistic Disp","Optimistic VF","Optimistic","Optimistic Text","Figtree",system-ui,sans-serif;font-weight:700;font-size:21px;color:var(--ink);letter-spacing:-.01em}.fixes>summary .fx-t::after{content:" +";color:#0064e0;font-weight:600}.fixes[open]>summary .fx-t::after{content:" \2212"}.fixes>summary .fx-s{font-size:14px;color:var(--ink-2)}table.fx td:first-child{width:56%}table.fx td,table.fx th{text-align:left!important}
@media (max-width:1360px){.sn{float:none;width:auto;margin:10px 0 0;border-left:2px solid var(--rule);padding-left:10px}.secbar-in,.secbar-list{padding-left:24px;padding-right:24px}.grid3{grid-template-columns:minmax(0,1fr);max-width:728px;padding:0 24px}.toc{display:none}
.meta{position:static;justify-self:stretch;width:auto;order:-1;margin-bottom:30px;display:flex;flex-wrap:wrap;gap:4px 28px}
.meta div{display:block;margin:0}.meta b{margin-right:8px}}
@media (max-width:860px){.cards{grid-template-columns:1fr}body{font-size:17px}}
"""

_logo = (HERE / "meta_logo_mono_black.svg").read_text()
_logo = re.sub(r"<defs>.*?</defs>", "", _logo, flags=re.S)
_logo = re.sub(r'<g id="Artboard_outline".*?</g>', "", _logo, flags=re.S)
LOGO = _logo.replace("<svg ", '<svg class="logo" role="img" aria-label="Meta" fill="#0064E0" ', 1)
CONTRIB = next((md[k + 1] for k, l in enumerate(md) if l.strip() == "## Contributors"), "").strip()
toc_show = [(sid, t) for sid, t in toc if t not in ("Contributors", "More details", "Citation")]
toc_html = "".join(f'<a href="#{sid}"><span>{k + 1:02d}</span>{e(t)}</a>' for k, (sid, t) in enumerate(toc_show))
JS = """<script>document.querySelectorAll('a[href^="#"]').forEach(function(a){a.addEventListener('click',function(){var d=document.getElementById(a.getAttribute('href').slice(1));for(;d;d=d.parentElement){if(d.tagName==='DETAILS'){d.open=true;}}});});(()=>{
const side=[...document.querySelectorAll('nav.toc a')], bar=document.getElementById('secbar'), list=[...document.querySelectorAll('#seclist a')];
const btn=document.getElementById('secbtn'), num=document.getElementById('secnum'), cur=document.getElementById('seccur');
const secs=list.map(a=>document.querySelector(a.getAttribute('href'))), toc=document.querySelector('nav.toc'), h1=document.querySelector('h1');
const update=()=>{
  let k=0; secs.forEach((s,i)=>{if(s&&s.getBoundingClientRect().top<120)k=i});
  [side,list].forEach(L=>L.forEach((a,i)=>a.classList.toggle('on',i===k)));
  num.textContent=list[k].querySelector('span').textContent; cur.textContent=list[k].lastChild.textContent;
  const anchor=(toc&&toc.offsetParent!==null)?toc:h1, gone=anchor.getBoundingClientRect().bottom<0;
  bar.classList.toggle('show',gone); if(!gone){bar.classList.remove('open');btn.setAttribute('aria-expanded','false')}
};
btn.addEventListener('click',()=>{const o=bar.classList.toggle('open');btn.setAttribute('aria-expanded',o)});
list.forEach(a=>a.addEventListener('click',()=>{bar.classList.remove('open');btn.setAttribute('aria-expanded','false')}));
addEventListener('scroll',update,{passive:true}); addEventListener('resize',update); update();
})()</script>"""



FIGTREE = base64.b64encode((HERE / "fonts/Figtree-wght.ttf").read_bytes()).decode()
_OPT = [("Regular", 400, "normal"), ("Medium", 500, "normal"), ("SemiBold", 600, "normal"), ("Bold", 700, "normal"), ("RegularIt", 400, "italic")]
_FD = os.environ.get("HB_FONT_DIR")
OPTI_FACE = "".join("@font-face{font-family:'Optimistic Brand';font-style:%s;font-weight:%d;font-display:swap;src:url(data:font/ttf;base64,%s) format('truetype')}"
                    % (st, w, base64.b64encode((pathlib.Path(_FD) / f"OptimisticV5_{n}.ttf").read_bytes()).decode()) for n, w, st in _OPT) if _FD else ""
FONTFACE = ("@font-face{font-family:'Figtree';font-style:normal;font-weight:300 900;font-display:swap;"
            f"src:url(data:font/ttf;base64,{FIGTREE}) format('truetype-variations'),url(data:font/ttf;base64,{FIGTREE}) format('truetype')}}")
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><style>{OPTI_FACE}{FONTFACE}{CSS}</style></head><body>
<div class="secbar" id="secbar"><div class="secbar-in"><button id="secbtn" aria-expanded="false" aria-controls="seclist">
<span class="num" id="secnum">01</span><span class="cur" id="seccur"></span>
<svg class="chev" viewBox="0 0 10 10" aria-hidden="true"><path d="M1,3 L5,7 L9,3" fill="none" stroke="currentColor" stroke-width="1.5"/></svg></button>
<span class="ttl">{e(title)}</span></div><nav class="secbar-list" id="seclist" aria-label="Sections">{toc_html}</nav></div>
<header class="brandbar"><a href="https://ai.meta.com/research/" aria-label="Meta">{LOGO}</a></header>
<h1>{e(title)}</h1>
<p class="authors">{", ".join(f'<span class="au">{e(x.strip())}</span>' for x in CONTRIB.split(","))}</p>
<p class="pubdate">December 2026</p>
<div class="grid3">
<nav class="toc" aria-label="Sections">{toc_html}</nav>
<main>
{body}
</main>
<aside class="meta"><div><b>Dataset</b><a href="https://huggingface.co/datasets/facebook/hackbench">Hugging Face</a></div>
<div><b>Technical report</b><a href="https://arxiv.org/abs/2610.38882">arXiv 2610.38882, Section 2</a></div></aside>
</div>
<footer>Figtree font: SIL Open Font License 1.1. HackBench · localization set (100 trajectories) and detection set (100 trajectories).</footer>
{JS}
</body></html>"""
OUT.write_text(page)
print(OUT, OUT.stat().st_size, "toc:", [t for _, t in toc])
