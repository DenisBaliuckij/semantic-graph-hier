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


def test_duplicate_sibling_headings_get_distinct_ids_and_edges():
    root = Section("RC", 0, None, "", [Section("Examples", 1, None, "", []),
                                        Section("Examples", 1, None, "", [])])
    g = build_graph(root, [], EMB, mode="strict")
    assert len({n["id"] for n in g["nodes"]}) == 3
    assert len(set(g["tree_edges"])) == len(g["tree_edges"]) == 2
    assert len({c for _, c in g["tree_edges"]}) == 2


def test_seeded_ids_unique():
    g = build_graph(ROOT, CONCEPTS + UNATTACHABLE_CONCEPTS, EMB, mode="seeded")
    ids = [n["id"] for n in g["nodes"]]
    assert len(ids) == len(set(ids))


def test_id_pinned_to_sha1():
    import hashlib
    g = build_graph(ROOT, CONCEPTS, EMB, mode="strict")
    ids = {n["id"] for n in g["nodes"]}
    assert "h_" + hashlib.sha1("RC\x1fposition".encode()).hexdigest()[:12] in ids
    assert "c_" + hashlib.sha1(
        "RC\x1fposition\x1fembedded".encode()).hexdigest()[:12] in ids


def test_seeded_mixed_case_places_each_concept():
    g = build_graph(ROOT, CONCEPTS + UNATTACHABLE_CONCEPTS, EMB, mode="seeded")
    kind = {n["label"]: n["kind"] for n in g["nodes"]}
    assert kind["embedded"] == "concept" and kind["tense"] == "concept"
    assert kind["zebra"] == "grown" and kind["stripe"] == "grown"
    parent = {n["label"]: n["parent"] for n in g["nodes"]}
    lab = {n["id"]: n["label"] for n in g["nodes"]}
    assert lab[parent["embedded"]] == "position"
    assert lab[parent["tense"]] == "finiteness"


def test_seeded_split_uses_same_scoring_as_strict():
    from ..attach import score_attachments
    sc = score_attachments(ROOT, UNATTACHABLE_CONCEPTS, EMB)
    assert all(s < 0.15 for _, s in sc.values())
    s = build_graph(ROOT, UNATTACHABLE_CONCEPTS, EMB, mode="strict")
    assert {n["kind"] for n in s["nodes"]} == {"heading", "concept"}
    d = build_graph(ROOT, UNATTACHABLE_CONCEPTS, EMB, mode="seeded")
    assert {n["kind"] for n in d["nodes"]} == {"heading", "grown"}


def test_no_second_encode_pass_in_seeded():
    class Counting(FakeEmbedder):
        calls = 0

        def encode(self, texts):
            Counting.calls += 1
            return super().encode(texts)
    e = Counting(EMB.table)
    build_graph(ROOT, CONCEPTS, e, mode="strict")
    strict_calls = Counting.calls
    Counting.calls = 0
    build_graph(ROOT, CONCEPTS, e, mode="seeded")
    assert Counting.calls == strict_calls


def test_cross_edges_map_to_real_nodes():
    a = Concept("alpha", "sa", ("RC", "position"), 1.0)
    b = Concept("beta", "sb", ("RC", "finiteness"), 1.0)
    z = Concept("zeta", "sz", ("RC", "position"), 1.0)  # outlier keeps centering non-degenerate
    emb = FakeEmbedder({heading_text(POS): [1, 0], heading_text(FIN): [0, 1],
                        concept_text(a): [1, 1], concept_text(b): [1, 1.1],
                        concept_text(z): [1, -2]})
    g = build_graph(ROOT, [a, b, z], emb, mode="strict")
    ids = {n["id"] for n in g["nodes"]}
    assert g["cross_edges"]
    assert all(x in ids and y in ids and w > 0 for x, y, w in g["cross_edges"])


def test_meta_model():
    class Named(FakeEmbedder):
        model_name = "fake-model"
    assert build_graph(ROOT, [], Named(EMB.table), "strict")["meta"]["model"] == "fake-model"
    assert build_graph(ROOT, [], EMB, "strict")["meta"]["model"] is None


def test_high_attach_threshold_routes_to_grown():
    lo = build_graph(ROOT, CONCEPTS, EMB, mode="seeded", attach_threshold=0.15)
    hi = build_graph(ROOT, CONCEPTS, EMB, mode="seeded", attach_threshold=1.01)
    assert sum(n["kind"] == "grown" for n in hi["nodes"]) >         sum(n["kind"] == "grown" for n in lo["nodes"])


def test_cross_cap_zero_and_high_threshold_give_no_cross_edges():
    a = Concept("alpha", "sa", ("RC", "position"), 1.0)
    b = Concept("beta", "sb", ("RC", "finiteness"), 1.0)
    z = Concept("zeta", "sz", ("RC", "position"), 1.0)  # outlier keeps centering non-degenerate
    emb = FakeEmbedder({heading_text(POS): [1, 0], heading_text(FIN): [0, 1],
                        concept_text(a): [1, 1], concept_text(b): [1, 1.1],
                        concept_text(z): [1, -2]})
    assert build_graph(ROOT, [a, b, z], emb, "strict")["cross_edges"]
    assert build_graph(ROOT, [a, b, z], emb, "strict", cross_cap=0)["cross_edges"] == []
    assert build_graph(ROOT, [a, b, z], emb, "strict", cross_threshold=1.5)["cross_edges"] == []
