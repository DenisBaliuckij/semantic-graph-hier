from ..render import render_compare, render_graph

SMALL_GRAPH = {
    "nodes": [
        {"id": "h0", "label": "Position", "full": "Position", "kind": "heading",
         "parent": None, "depth": 0, "sentence": ""},
        {"id": "c0", "label": "Coreference <chain> & co", "full": "Coreference <chain> & co",
         "kind": "concept", "parent": "h0", "depth": 1, "sentence": 'A "quoted" sentence.'},
        {"id": "c1", "label": "Anaphora", "full": "Anaphora", "kind": "grown",
         "parent": "h0", "depth": 1, "sentence": "Another."},
    ],
    "tree_edges": [("h0", "c0"), ("h0", "c1")],
    "cross_edges": [("c0", "c1", 0.8)],
    "meta": {},
}


def test_render_embeds_all_node_labels_and_tooltips():
    html = render_graph(SMALL_GRAPH, "RC")
    assert "Position" in html
    # legend swatch + one drawn edge
    assert html.count('<line class="cross" x1=') == 2
    assert "<title>0.800</title>" in html
    assert SMALL_GRAPH["nodes"][0]["full"] in html


def test_long_label_truncated_in_visible_text():
    g = {"nodes": [{"id": "x", "label": "z" * 80, "full": "z" * 80, "kind": "concept",
                    "parent": None, "depth": 0, "sentence": ""}],
         "tree_edges": [], "cross_edges": [], "meta": {}}
    html = render_graph(g, "t")
    assert "z" * 80 in html
    assert "…" in html
    import re
    visible = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    visible = re.sub(r"<title>.*?</title>", "", visible, flags=re.S)
    visible = re.sub(r'<[^>]*>', lambda m: m.group(0) if False else "", visible)
    assert "z" * 39 + "…" in visible
    assert "z" * 80 not in visible
    assert 'title="' + "z" * 80 in html


def test_compare_page_contains_both_modes():
    html = render_compare(SMALL_GRAPH, SMALL_GRAPH, "RC")
    assert html.count('class="pane"') == 2


def test_html_is_escaped_and_standalone():
    html = render_graph(SMALL_GRAPH, "RC")
    assert "<chain>" not in html
    assert "&lt;chain&gt;" in html
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in html


def test_script_breakout_is_neutralised():
    g = {"nodes": [{"id": "x", "label": "a</script><b>", "full": "a</script><b>",
                    "kind": "concept", "parent": None, "depth": 0,
                    "sentence": "s</script><b>bold"}],
         "tree_edges": [], "cross_edges": [], "meta": {}}
    html = render_graph(g, "t")
    # intentional closers: JSON blob + page JS
    assert html.count("</script>") == 2
    assert "<b>" not in html
    blob = html.split('class="graph-data">')[1].split("</script>")[0]
    assert "</script>" not in blob and r"\u003c" in blob
