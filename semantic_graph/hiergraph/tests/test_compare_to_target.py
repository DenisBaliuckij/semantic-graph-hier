from hiergraph.compare_to_target import ANDREWS_TARGET, diff_to_target


def graph_from_nested(tree: dict) -> dict:
    nodes = []

    def walk(sub, parent, depth):
        for name, children in sub.items():
            nodes.append({"id": f"n{len(nodes)}", "label": name, "full": name,
                          "kind": "concept", "parent": parent, "depth": depth,
                          "sentence": None})
            walk(children, nodes[-1]["id"], depth + 1)

    walk(tree, None, 0)
    return {"nodes": nodes, "tree_edges": [], "cross_edges": [], "meta": {}}


def test_perfect_match_reports_no_missing():
    g = graph_from_nested(ANDREWS_TARGET)
    d = diff_to_target(g, ANDREWS_TARGET)
    assert d["missing"] == [] and set(d["present"]) >= {"position", "islands", "movement"}
    assert d["extra"] == []


def test_missing_node_reported():
    g = graph_from_nested({"RC": {"position": {}}})
    d = diff_to_target(g, ANDREWS_TARGET)
    assert "finiteness" in d["missing"]


def test_extra_and_case_insensitive():
    g = graph_from_nested({"rc": {"Position": {}, "Foo  Bar": {}}})
    d = diff_to_target(g, ANDREWS_TARGET)
    assert "position" in d["present"] and "rc" in d["present"]
    assert d["extra"] == ["foo bar"]
