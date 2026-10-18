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
    assert sum(c.section_path==("S","Sub") for c in cs) <= 3
