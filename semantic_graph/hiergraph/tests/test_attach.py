from ..attach import Branch, attach_concepts, cross_links, grow_branches
from ..concepts import Concept
from ..sections import Section
from .fixtures import FakeEmbedder


def test_concept_attaches_to_nearest_heading():
    root = Section("RC", 0, None, "", [Section("position", 1, None, "", []),
                                       Section("finiteness", 1, None, "", [])])
    cs = [Concept("embedded", "s", ("RC", "position"), 2.0)]
    emb = FakeEmbedder({"position": [1, 0], "finiteness": [0, 1], "embedded": [0.9, 0.1]})
    assert attach_concepts(root, cs, emb)["embedded"] == ("RC", "position")


def test_term_equal_to_heading_is_dropped():
    root = Section("RC", 0, None, "", [Section("position", 1, None, "", [])])
    cs = [Concept("position", "s", ("RC",), 1.0)]
    emb = FakeEmbedder({"position": [1, 0]})
    assert "position" not in attach_concepts(root, cs, emb)


def test_cross_links_respect_threshold_and_cap():
    emb = FakeEmbedder({"a": [1, 0], "b": [0.99, 0.01], "c": [0, 1]})
    links = cross_links(["a", "b", "c"], emb, threshold=0.9, max_per_node=3)
    pairs = {frozenset((x, y)) for x, y, _ in links}
    assert frozenset(("a", "b")) in pairs and frozenset(("a", "c")) not in pairs


def test_cross_links_skip_same_branch_and_cap():
    emb = FakeEmbedder({"a": [1, 0], "b": [1, 0.01], "c": [1, 0.02]})
    same = cross_links(["a", "b"], emb, threshold=0.5, branch_of={"a": ("R", "x"), "b": ("R", "x")})
    assert same == []
    capped = cross_links(["a", "b", "c"], emb, threshold=0.5, max_per_node=1)
    deg = {}
    for x, y, _ in capped:
        deg[x] = deg.get(x, 0) + 1
        deg[y] = deg.get(y, 0) + 1
    assert all(d <= 1 for d in deg.values()) and capped


def test_grow_branches_clusters_and_labels_by_salience():
    emb = FakeEmbedder({"a1": [1, 0], "a2": [0.95, 0.05], "b1": [0, 1],
                        "b2": [0.05, 0.95], "lone": [-1, -1]})
    cs = [Concept("a1", "s", (), 1.0), Concept("a2", "s", (), 3.0),
          Concept("b1", "s", (), 2.0), Concept("b2", "s", (), 1.0)]
    branches = grow_branches(cs, emb, min_cluster=2)
    labels = {b.label for b in branches}
    assert labels == {"a2", "b1"}
    assert all(isinstance(b, Branch) and len(b.concepts) == 2 for b in branches)
    assert grow_branches([], emb) == []
