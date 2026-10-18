from ..attach import (Branch, attach_concepts, concept_text, cross_links,
                      grow_branches, heading_text)
from ..concepts import Concept
from ..sections import Section
from .fixtures import FakeEmbedder


def C(term, path=(), sal=1.0):
    return Concept(term, f"sent about {term}", path, sal)


def test_concept_attaches_to_nearest_heading():
    pos = Section("position", 1, None, "", [])
    fin = Section("finiteness", 1, None, "", [])
    root = Section("RC", 0, None, "", [pos, fin])
    c = C("embedded", ("RC", "position"), 2.0)
    emb = FakeEmbedder({heading_text(pos): [1, 0], heading_text(fin): [0, 1],
                        concept_text(c): [0.9, 0.1]})
    assert attach_concepts(root, [c], emb)["embedded"] == ("RC", "position")


def test_context_is_used_not_bare_term():
    pos = Section("position", 1, None, "Position of the clause. More.", [])
    assert heading_text(pos) == "position: Position of the clause"
    assert concept_text(C("free")) == "free: sent about free"
    root = Section("RC", 0, None, "", [pos])
    c = C("free")
    emb = FakeEmbedder({"free": [0, 1], heading_text(pos): [1, 0],
                        concept_text(c): [1, 0]})
    assert attach_concepts(root, [c], emb)["free"] == ("RC", "position")


def test_term_equal_to_heading_is_dropped():
    root = Section("RC", 0, None, "", [Section("position", 1, None, "", [])])
    emb = FakeEmbedder({"position": [1, 0]})
    assert "position" not in attach_concepts(root, [C("position", ("RC",))], emb)


def test_term_equal_after_normalization_is_dropped_and_flag_off_keeps():
    root = Section("RC", 0, None, "", [Section("Word Order", 1, None, "", [])])
    c = C("the word-order!".replace("-", " "))
    emb = FakeEmbedder({"x": [1, 0]})
    assert attach_concepts(root, [c], emb) == {}
    assert c.term in attach_concepts(root, [c], emb, drop_if_heading=False)


def test_cross_links_respect_threshold_and_cap():
    cs = [C("a", ("R", "x")), C("b", ("R", "y")), C("c", ("R", "z"))]
    emb = FakeEmbedder({concept_text(cs[0]): [1, 0], concept_text(cs[1]): [0.99, 0.01],
                        concept_text(cs[2]): [0, 1]})
    links = cross_links(cs, emb, threshold=0.9, max_per_node=3)
    pairs = {frozenset((x, y)) for x, y, _ in links}
    assert frozenset(("a", "b")) in pairs and frozenset(("a", "c")) not in pairs


def test_cross_links_cap_per_node():
    cs = [C("a", ("R", "x")), C("b", ("R", "y")), C("c", ("R", "z"))]
    emb = FakeEmbedder({concept_text(cs[0]): [1, 0], concept_text(cs[1]): [1, 0.01],
                        concept_text(cs[2]): [1, 0.02]})
    capped = cross_links(cs, emb, threshold=0.5, max_per_node=1)
    deg = {}
    for x, y, _ in capped:
        deg[x] = deg.get(x, 0) + 1
        deg[y] = deg.get(y, 0) + 1
    assert capped and all(d <= 1 for d in deg.values())


def test_same_branch_concepts_not_linked_by_default():
    cs = [C("a", ("R", "x")), C("b", ("R", "x"))]
    emb = FakeEmbedder({concept_text(cs[0]): [1, 0], concept_text(cs[1]): [1, 0]})
    assert cross_links(cs, emb, threshold=0.5) == []


def test_grow_branches_clusters_and_labels_by_salience():
    cs = [C("a1", sal=1.0), C("a2", sal=3.0), C("b1", sal=2.0), C("b2", sal=1.0)]
    vecs = [[1, 0], [0.95, 0.05], [0, 1], [0.05, 0.95]]
    emb = FakeEmbedder({concept_text(c): v for c, v in zip(cs, vecs)})
    branches = grow_branches(cs, emb, min_cluster=2)
    assert {b.label for b in branches} == {"a2", "b1"}
    assert all(isinstance(b, Branch) and len(b.concepts) == 2 for b in branches)
    assert grow_branches([], emb) == []
