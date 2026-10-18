from ..attach import (Branch, center, score_attachments, attach_concepts, concept_text, cross_links,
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
    assert attach_concepts(root, [c], emb, center=False)["embedded"] == ("RC", "position")


def test_context_is_used_not_bare_term():
    pos = Section("position", 1, None, "Position of the clause. More.", [])
    assert heading_text(pos) == "position: Position of the clause"
    assert concept_text(C("free")) == "free: sent about free"
    root = Section("RC", 0, None, "", [pos])
    c = C("free")
    emb = FakeEmbedder({"free": [0, 1], heading_text(pos): [1, 0],
                        concept_text(c): [1, 0]})
    assert attach_concepts(root, [c], emb, center=False)["free"] == ("RC", "position")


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
    links = cross_links(cs, emb, threshold=0.9, max_per_node=3, center=False)
    pairs = {frozenset((x, y)) for x, y, _ in links}
    assert frozenset(("a", "b")) in pairs and frozenset(("a", "c")) not in pairs


def test_cross_links_cap_per_node():
    cs = [C("a", ("R", "x")), C("b", ("R", "y")), C("c", ("R", "z"))]
    emb = FakeEmbedder({concept_text(cs[0]): [1, 0], concept_text(cs[1]): [1, 0.01],
                        concept_text(cs[2]): [1, 0.02]})
    capped = cross_links(cs, emb, threshold=0.5, max_per_node=1, center=False)
    deg = {}
    for x, y, _ in capped:
        deg[x] = deg.get(x, 0) + 1
        deg[y] = deg.get(y, 0) + 1
    assert capped and all(d <= 1 for d in deg.values())


def test_same_branch_concepts_not_linked_by_default():
    cs = [C("a", ("R", "x")), C("b", ("R", "x"))]
    emb = FakeEmbedder({concept_text(cs[0]): [1, 0], concept_text(cs[1]): [1, 0]})
    assert cross_links(cs, emb, threshold=0.5, center=False) == []


def test_grow_branches_clusters_and_labels_by_salience():
    cs = [C("a1", sal=1.0), C("a2", sal=3.0), C("b1", sal=2.0), C("b2", sal=1.0)]
    vecs = [[1, 0], [0.95, 0.05], [0, 1], [0.05, 0.95]]
    emb = FakeEmbedder({concept_text(c): v for c, v in zip(cs, vecs)})
    branches = grow_branches(cs, emb, min_cluster=2)
    assert {b.label for b in branches} == {"a2", "b1"}
    assert all(isinstance(b, Branch) and len(b.concepts) == 2 for b in branches)
    assert grow_branches([], emb) == []


def test_center_helper():
    import numpy as np
    V = np.array([[1.0, 0], [3.0, 0]])
    assert np.allclose(center(V), [[-1, 0], [1, 0]])
    one = np.array([[1.0, 2.0]])
    assert np.array_equal(center(one), one)
    assert len(center(np.zeros((0, 2)))) == 0


def _aniso():
    # all vectors dominated by a common direction (x); distinct y offsets
    pos = Section("position", 1, None, "", [])
    fin = Section("finiteness", 1, None, "", [])
    root = Section("RC", 0, None, "", [pos, fin])
    # headings: fin has bigger x (common dir), pos has small distinct +y
    table = {heading_text(pos): [10, 1], heading_text(fin): [10.5, -1]}
    cs = [C("p1", ("RC",)), C("p2", ("RC",)), C("f1", ("RC",)), C("f2", ("RC",))]
    for c, v in zip(cs, ([9.5, 1.0], [9.6, 1.2], [10.4, -1.0], [10.5, -1.2])):
        table[concept_text(c)] = v
    return root, cs, FakeEmbedder(table)


def test_centering_recovers_nearest_heading_under_anisotropy():
    root, cs, emb = _aniso()
    raw = attach_concepts(root, cs, emb, center=False)
    cen = attach_concepts(root, cs, emb, center=True)
    assert cen["p1"] == cen["p2"] == ("RC", "position")
    assert cen["f1"] == cen["f2"] == ("RC", "finiteness")
    # raw cosines are all ~1 and dominated by the common direction
    sc_raw = score_attachments(root, cs, emb, center=False)
    assert min(v for _, v in sc_raw.values()) > 0.9
    sc_cen = score_attachments(root, cs, emb, center=True)
    assert min(v for _, v in sc_cen.values()) < 0.0 or         min(v for _, v in sc_cen.values()) < min(v for _, v in sc_raw.values())


def test_centering_makes_cross_links_more_discriminative():
    root, cs, emb = _aniso()
    cs = [Concept(c.term, c.sentence, (f"b{i}",), c.salience) for i, c in enumerate(cs)]
    raw = cross_links(cs, emb, threshold=0.9, max_per_node=3, center=False)
    cen = cross_links(cs, emb, threshold=0.9, max_per_node=3, center=True)
    assert len(raw) == 6            # hairball: everything links
    assert len(cen) < len(raw)
    pairs = {frozenset((a, b)) for a, b, _ in cen}
    assert frozenset(("p1", "p2")) in pairs and frozenset(("p1", "f1")) not in pairs
