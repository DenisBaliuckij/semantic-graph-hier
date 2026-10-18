from hiergraph.concepts import extract_concepts
from hiergraph.sections import Section


def test_salient_terms_kept_boilerplate_dropped():
    root = Section("RC",0,None,"",[Section("Islands",1,None,
        "Islands block movement. Movement is blocked by islands.",[])])
    stub = lambda t: [(p, s) for s in t.split(". ") if s
                      for p in ("islands","movement") if p in s.lower()]
    cs = extract_concepts(root, stub, max_per_section=5, min_salience=0.0)
    assert {"islands","movement"} <= {c.term for c in cs}
    assert all(c.sentence for c in cs)   # every concept keeps its sentence


def test_max_per_section_caps_node_count():
    body = ". ".join(f"term{i} appears" for i in range(20))
    root = Section("S",0,None,"",[Section("Sub",1,None,body,[])])
    stub = lambda t: [(w, s) for s in t.split(". ") for w in s.split() if w.startswith("term")]
    cs = extract_concepts(root, stub, max_per_section=3, min_salience=0.0)
    assert sum(c.section_path==("S","Sub") for c in cs) == 3


def test_salience_ratio_drops_common_keeps_specific():
    def sec(title, words):
        return Section(title, 1, None, " ".join(words), [])
    root = Section("Art", 0, None, "", [
        sec("A", ["common"] + ["alpha"] * 3),
        sec("B", ["common"] + ["beta"] * 3),
        sec("C", ["common"] * 6),
    ])
    stub = lambda t: [(w, "sent " + w) for w in t.split()]
    cs = extract_concepts(root, stub)  # default min_salience=1.0
    by = {(c.section_path[-1], c.term): c for c in cs}
    assert ("A", "common") not in by and ("B", "common") not in by
    assert by[("A", "alpha")].salience > 1.0
    assert by[("B", "beta")].salience > 1.0
    assert by[("C", "common")].salience > 1.0


def test_empty_sentence_never_yields_empty_concept_sentence():
    root = Section("R", 0, None, "", [Section("S", 1, None, "x y", [])])
    stub = lambda t: [("islands", "  "), ("movement", "Movement is blocked.")]
    cs = extract_concepts(root, stub, min_salience=0.0)
    assert {c.term for c in cs} == {"movement"}
    assert all(c.sentence.strip() for c in cs)


def test_academic_stopwords_dropped_target_terms_kept():
    from hiergraph.concepts import ACADEMIC_STOPWORDS
    root = Section("RC", 0, None, "", [Section("S", 1, None,
        "example islands. example islands.", [])])
    stub = lambda t: [(p, s) for s in t.split(". ") if s
                      for p in ("example", "islands") if p in s.lower()]
    terms = {c.term for c in extract_concepts(root, stub, min_salience=0.0)}
    assert "example" not in terms and "islands" in terms
    targets = {"islands", "movement", "omission", "external", "internal", "free",
               "reduced", "nominalized", "marking", "processes", "position",
               "finiteness", "constraints", "accessibility", "embedded", "adjoined"}
    assert not (targets & ACADEMIC_STOPWORDS)
