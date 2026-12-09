"""Write the GitHub-markdown version of the post: README.md with every number table replaced by a PNG of the
table as drawn on the page (figures/tableN.png from make_figures.py) and chart-data tables dropped.
Usage: python make_markdown.py OUT.md [IMAGE_PREFIX]   e.g. python make_markdown.py ../README.md source/"""
import re, sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
out, prefix = pathlib.Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "")
CHART_TABLES = ("Clean labeled clean",)  # tables the page draws as charts (their chart PNG is already in the text)
md = (HERE / "README.md").read_text()
md = re.sub(r"\A<!--.*?-->\s*", "", md, flags=re.S)
def _inc(m):  # <!-- include: FILE --> is a hidden comment on GitHub: paste the file in as a code block
    f = HERE / m.group(1); fence = "`" * max(3, max((len(x) for x in re.findall(r"`+", f.read_text())), default=0) + 1)
    return f"{fence}{'json' if f.suffix == '.json' else 'text'}\n{f.read_text().rstrip()}\n{fence}"
md = re.sub(r"<!--\s*include:\s*(\S+)\s*-->", _inc, md)
lines, res, i = md.split("\n"), [], 0
while i < len(lines):
    if lines[i].startswith("|"):
        j = i
        while j < len(lines) and lines[j].startswith("|"): j += 1
        if any(k in lines[i] for k in CHART_TABLES):
            while j < len(lines) and not lines[j].strip(): j += 1
            i = j; continue
        cap = next((l for l in lines[j:j + 4] if l.startswith("_Table ")), "")
        m = re.match(r"_Table (\d+)\.", cap)
        if not m: sys.exit(f"no Table caption after the table at line {i + 1}")
        res.append(f"![Table {m.group(1)}](figures/table{m.group(1)}.png)"); i = j; continue
    res.append(lines[i]); i += 1
txt = "\n".join(res)
if prefix: txt = re.sub(r"\]\(figures/", f"]({prefix}figures/", txt)
out.write_text(txt); print(out, len(txt))
