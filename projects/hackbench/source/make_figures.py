"""Render each chart of the built page to figures/NAME.png (previews for the GitHub view of README.md).
Needs playwright + chromium. Usage: python make_figures.py [index.html]  (HB_FIG_SCALE=4 for higher resolution; default 2)"""
import os, sys, pathlib
from playwright.sync_api import sync_playwright
HERE = pathlib.Path(__file__).resolve().parent
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "index.html"
SHOTS = [("hero", "figure.wide:not(.img)", 0), ("overview", "figure.wide.img", 0), ("construction", "figure.wide.img", 1),
         ("cleanhack", "figure.mid", 0),
         ("bytype", "figure.heatfig", 0), ("scaling", "figure.mid2", 0), ("cost", "#cost ~ .numwrap", 0)]
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=float(os.environ.get("HB_FIG_SCALE", "2")))
    pg.goto(SRC.resolve().as_uri()); pg.wait_for_timeout(500)
    pg.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")  # the appendix is folded on the page
    pg.add_style_tag(content="figcaption{display:none!important}.secbar{display:none!important}figure,.numwrap{background:#fff;padding:8px 0}")
    (HERE / "figures").mkdir(exist_ok=True)
    for name, sel, k in SHOTS:
        el = pg.query_selector_all(sel)[k]; el.scroll_into_view_if_needed(); pg.wait_for_timeout(100)
        el.screenshot(path=str(HERE / "figures" / f"{name}.png")); print(name, el.bounding_box()["width"])
    # number tables (Tables 1-4) as drawn on the page, for the markdown version of the post
    for el in pg.query_selector_all("div.tbl"):
        cap = el.evaluate("e => { let n = e.nextElementSibling; while (n && !n.classList.contains('caption')) n = n.nextElementSibling; return n ? n.textContent : ''; }")
        num = cap.split(".")[0].replace("Table", "").strip()
        if not num.isdigit() or num == "5": continue  # Table 5 is the cost shot above
        el.scroll_into_view_if_needed(); pg.wait_for_timeout(100)
        el.screenshot(path=str(HERE / "figures" / f"table{num}.png")); print(f"table{num}", el.bounding_box()["width"])
    b.close()
