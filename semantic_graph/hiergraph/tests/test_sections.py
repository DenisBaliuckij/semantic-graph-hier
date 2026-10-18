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
    assert len(root.children) == 1
    c = root.children[0]
    assert (c.title, c.number, c.depth) == ("Constraints", "3", 1)
    assert c.body == "Islands block movement."
    assert len(c.children) == 1
    assert (c.children[0].title, c.children[0].number, c.children[0].depth) == ("Islands", "3.1", 2)


def test_bold_body_size_heading_detected(tmp_path):
    pdf = make_pdf(tmp_path/"d.pdf", [
        ("Introduction", 10, True),
        ("This is a fairly long body sentence about syntax and movement.", 10, False),
        ("Methods", 10, True),
        ("Another fairly long body sentence describing the corpus used here.", 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Introduction", "Methods"]
    assert "syntax" in root.children[0].body


def test_numeric_body_line_is_not_heading(tmp_path):
    pdf = make_pdf(tmp_path/"e.pdf", [
        ("1 Introduction", 10, False),
        ("10 participants were recruited from the cohort.", 10, False),
        ("They answered a questionnaire about relative clauses.", 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Introduction"]
    assert "10 participants" in root.children[0].body
    assert root.children[0].children == []


def test_mixed_font_and_numbering_depth_consistent(tmp_path):
    pdf = make_pdf(tmp_path/"f.pdf", [
        ("Title of paper", 18, True),
        ("Overview", 14, True),
        ("Some long body text goes right here in this paragraph.", 10, False),
        ("1 Details", 10, True),
        ("More long body text goes right here in this paragraph.", 10, False),
    ])
    root = extract_sections(str(pdf))
    assert root.children[0].title == "Overview"
    assert root.children[0].children[0].title == "Details"
    assert root.children[0].children[0].depth == 2


def test_toc_builds_tree(tmp_path):
    import fitz
    src = make_pdf(tmp_path/"g.pdf", [
        ("Alpha", 10, False), ("Alpha body text sentence.", 10, False),
        ("Beta", 10, False), ("Beta body text sentence.", 10, False),
    ])
    doc = fitz.open(str(src))
    doc.set_toc([[1, "Alpha", 1], [2, "Beta", 1]])
    out = tmp_path/"g_toc.pdf"
    doc.save(str(out))
    doc.close()
    root = extract_sections(str(out))
    assert [c.title for c in root.children] == ["Alpha"]
    beta = root.children[0].children[0]
    assert beta.title == "Beta" and beta.depth == 2
    assert "Alpha body" in root.children[0].body
    assert "Beta body" in beta.body


def test_unstructured_pdf_degrades_to_single_root(tmp_path):
    pdf = make_pdf(tmp_path/"c.pdf", [("one two three four five.", 10, False)])
    root = extract_sections(str(pdf))
    assert root.children == [] and root.body
