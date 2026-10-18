"""Standalone HTML rendering of a hierarchical semantic graph.

The tree and SVG are generated server-side (so they are testable as strings);
a little inline JS only handles expand/collapse. No external dependencies.
"""
import json
from html import escape

MAX_LABEL = 40
ROW_H = 22
COL_W = 170

CSS = """
:root{color-scheme:light;--surface-1:#fcfcfb;--page:#f9f9f7;--text-primary:#0b0b0b;
--text-secondary:#52514e;--muted:#898781;--border:rgba(11,11,11,.10);--accent:#2a78d6;
--c-heading:#2a78d6;--c-concept:#eb6834;--c-grown:#1baf7a;--edge:#c3c2b7}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;
--surface-1:#1a1a19;--page:#0d0d0d;--text-primary:#fff;--text-secondary:#c3c2b7;
--border:rgba(255,255,255,.10);--muted:#b5b3aa;--accent:#3987e5;--c-heading:#3987e5;--c-concept:#d95926;
--c-grown:#199e70;--edge:#45443f}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--text-primary);
font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif}
header{padding:14px 20px;background:var(--surface-1);border-bottom:1px solid var(--border)}
header h1{font-size:16px;margin:0}
.legend{font-size:12px;color:var(--text-secondary);margin-top:6px}
.legend svg{vertical-align:middle}
.panes{display:flex;gap:12px;padding:12px;align-items:flex-start}
.pane{flex:1;min-width:0;background:var(--surface-1);border:1px solid var(--border);
border-radius:6px;padding:10px;overflow:auto}
.pane h2{font-size:14px;margin:0 0 8px}
.tree ul{list-style:none;margin:0;padding-left:18px}
.tree{font-size:13px}
.tree summary{cursor:pointer}
.tree .leaf{padding-left:14px}
.tree .sent{color:var(--muted);font-size:11.5px;display:block;padding-left:14px}
.k-heading{color:var(--c-heading);font-weight:600}
.k-concept{color:var(--c-concept)}
.k-grown{color:var(--c-grown)}
svg.graph{display:block;margin-top:12px;border-top:1px solid var(--border)}
svg text{font-size:11px;fill:var(--text-primary)}
line.tree-edge{stroke:var(--edge);stroke-width:1.4}
line.cross{stroke:var(--accent);stroke-width:1.2;stroke-dasharray:4 3;opacity:.8}
circle.k-heading{fill:var(--c-heading)}circle.k-concept{fill:var(--c-concept)}
circle.k-grown{fill:var(--c-grown)}
button{font:inherit;font-size:12px;margin-right:6px}
"""

JS = """
document.querySelectorAll('button[data-act]').forEach(function(b){
b.addEventListener('click',function(){
var open=b.dataset.act==='open';
b.closest('.pane').querySelectorAll('details').forEach(function(d){d.open=open});});});
"""


def _trunc(text):
    return text if len(text) <= MAX_LABEL else text[:MAX_LABEL - 1] + "…"


def _tip(n):
    tip = n["full"]
    if n.get("sentence"):
        tip += "\n" + n["sentence"]
    return escape(tip, quote=True)


def _children(graph):
    """Map parent id -> child nodes; roots (parent None/unknown) under None."""
    ids = {n["id"] for n in graph["nodes"]}
    kids = {}
    for n in graph["nodes"]:
        p = n.get("parent")
        kids.setdefault(p if p in ids else None, []).append(n)
    return kids


def _tree_html(kids, parent=None):
    out = ["<ul>"]
    for n in kids.get(parent, []):
        label = (f'<span class="k-{escape(n["kind"])}" title="{_tip(n)}">'
                 f'{escape(_trunc(n["label"]))}</span>')
        sent = f'<span class="sent">{escape(n["sentence"])}</span>' if n.get("sentence") else ""
        if kids.get(n["id"]):
            out.append(f"<li><details open><summary>{label}</summary>{sent}"
                       f"{_tree_html(kids, n['id'])}</details></li>")
        else:
            out.append(f'<li class="leaf">{label}{sent}</li>')
    out.append("</ul>")
    return "".join(out)


def _svg_html(graph, kids):
    pos = {}
    row = [0]

    def walk(parent):
        for n in kids.get(parent, []):
            pos[n["id"]] = (12 + n["depth"] * COL_W, 14 + row[0] * ROW_H)
            row[0] += 1
            walk(n["id"])

    walk(None)
    width = max((x for x, _ in pos.values()), default=0) + COL_W + 60
    height = row[0] * ROW_H + 20
    parts = [f'<svg class="graph" xmlns="http://www.w3.org/2000/svg" '
             f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    for a, b in graph["tree_edges"]:
        if a in pos and b in pos:
            parts.append(f'<line class="tree-edge" x1="{pos[a][0]}" y1="{pos[a][1]}" '
                         f'x2="{pos[b][0]}" y2="{pos[b][1]}"/>')
    for e in graph["cross_edges"]:
        a, b = e[0], e[1]
        if a in pos and b in pos:
            w = f"<title>{float(e[2]):.3f}</title>" if len(e) > 2 else ""
            parts.append(f'<line class="cross" x1="{pos[a][0]}" y1="{pos[a][1]}" '
                         f'x2="{pos[b][0]}" y2="{pos[b][1]}">{w}</line>')
    for n in graph["nodes"]:
        x, y = pos[n["id"]]
        parts.append(f'<g><title>{_tip(n)}</title><circle class="k-{escape(n["kind"])}" '
                     f'cx="{x}" cy="{y}" r="5"/><text x="{x + 9}" y="{y + 4}">'
                     f'{escape(_trunc(n["label"]))}</text></g>')
    parts.append("</svg>")
    return "".join(parts)


def _json_blob(graph):
    s = json.dumps(graph, ensure_ascii=False)
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _pane(graph, heading):
    kids = _children(graph)
    return (f'<div class="pane"><h2>{escape(heading)}</h2>'
            '<div><button data-act="open">Expand all</button>'
            '<button data-act="close">Collapse all</button></div>'
            f'<div class="tree">{_tree_html(kids)}</div>{_svg_html(graph, kids)}'
            f'<script type="application/json" class="graph-data">{_json_blob(graph)}</script>'
            '</div>')


def _page(title, body):
    legend = ('<div class="legend">Solid = hierarchy; '
              '<svg width="30" height="8" xmlns="http://www.w3.org/2000/svg">'
              '<line class="cross" x1="0" y1="4" x2="30" y2="4"/></svg> '
              'dashed = embedding cross-link</div>')
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)}</title><style>{CSS}</style></head><body>'
            f'<header><h1>{escape(title)}</h1>{legend}</header>{body}'
            f'<script>{JS}</script></body></html>')


def render_graph(graph: dict, title: str) -> str:
    return _page(title, f'<div class="panes">{_pane(graph, title)}</div>')


def render_compare(strict: dict, seeded: dict, title: str) -> str:
    return _page(title, '<div class="panes">' + _pane(strict, "Strict") +
                 _pane(seeded, "Seeded") + "</div>")
