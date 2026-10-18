from hiergraph.sections import extract_sections
from hiergraph.tests.fixtures import make_pdf


def test_font_tiers_build_nested_tree(tmp_path):
    pdf = make_pdf(tmp_path/"a.pdf", [
        ("Relative clauses", 18, True),
        ("Position", 14, True), ("Embedded clauses are common.", 10, False),
        ("External", 12, True), ("An external head sits outside.", 10, False),
    ])
    root = extract_sections(str(pdf))
    assert root.children[0].title == "Position"
    assert root.children[0].children[0].title == "External"
    assert "external head" in root.children[0].children[0].body.lower()


def test_numbered_fallback_when_no_font_signal(tmp_path):
    pdf = make_pdf(tmp_path/"b.pdf", [("3 Constraints", 10, False),
        ("Islands block movement.", 10, False), ("3.1 Islands", 10, False)])
    root = extract_sections(str(pdf))
    titles = [c.title for c in root.children]
    assert "Constraints" in " ".join(titles) or root.children[0].number == "3"


def test_unstructured_pdf_degrades_to_single_root(tmp_path):
    pdf = make_pdf(tmp_path/"c.pdf", [("one two three four five.", 10, False)])
    root = extract_sections(str(pdf))
    assert root.children == [] and root.body
