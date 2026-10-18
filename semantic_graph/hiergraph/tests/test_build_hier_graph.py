from ..attach import concept_text, heading_text
from ..build_hier_graph import build_graph
from ..concepts import Concept
from ..sections import Section
from .fixtures import FakeEmbedder


def C(term, path=()):
    return Concept(term, f"sent about {term}", path, 1.0)


POS = Section("position", 1, None, "", [])
FIN = Section("finiteness", 1, None, "", [])
ROOT = Section("RC", 0, None, "", [POS, FIN])
CONCEPTS = [C("embedded", ("RC", "position")), C("tense", ("RC", "finiteness"))]
UNATTACHABLE_CONCEPTS = [C("zebra"), C("stripe")]
EMB = FakeEmbedder({
    heading_text(POS): [1, 0, 0], heading_text(FIN): [0, 1, 0],
    concept_text(CONCEPTS[0]): [0.9, 0.1, 0],
    concept_text(CONCEPTS[1]): [0.1, 0.9, 0],
    concept_text(UNATTACHABLE_CONCEPTS[0]): [0, 0, 1],
    concept_text(UNATTACHABLE_CONCEPTS[1]): [0, 0.0, 0.9],
})


def test_strict_has_no_grown_nodes():
    g = build_graph(ROOT, CONCEPTS, EMB, mode="strict")
    assert all(n["kind"] != "grown" for n in g["nodes"])


def test_strict_attaches_unattachable_by_argmax():
    g = build_graph(ROOT, UNATTACHABLE_CONCEPTS, EMB, mode="strict")
    assert sum(n["kind"] == "concept" for n in g["nodes"]) == 2


def test_seeded_may_add_grown_nodes():
    g = build_graph(ROOT, UNATTACHABLE_CONCEPTS, EMB, mode="seeded")
    assert any(n["kind"] == "grown" for n in g["nodes"])


def test_every_tree_edge_references_real_nodes():
    for mode in ("strict", "seeded"):
        g = build_graph(ROOT, CONCEPTS + UNATTACHABLE_CONCEPTS, EMB, mode=mode)
        ids = {n["id"] for n in g["nodes"]}
        assert len(ids) == len(g["nodes"])
        assert all(p in ids and c in ids for p, c in g["tree_edges"])
        assert all(a in ids and b in ids for a, b, _ in g["cross_edges"])


def test_childless_heading_still_a_node():
    g = build_graph(Section("RC", 0, None, "", [Section("empty", 1, None, "", [])]),
                    [], EMB, mode="strict")
    assert any(n["label"] == "empty" for n in g["nodes"])


def test_ids_stable_and_meta():
    g1 = build_graph(ROOT, CONCEPTS, EMB, mode="strict")
    g2 = build_graph(ROOT, CONCEPTS, EMB, mode="strict")
    assert [n["id"] for n in g1["nodes"]] == [n["id"] for n in g2["nodes"]]
    assert g1["meta"]["mode"] == "strict"
    assert g1["meta"]["num_concepts"] == 2 and g1["meta"]["num_headings"] == 3
