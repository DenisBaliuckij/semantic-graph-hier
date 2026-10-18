from hiergraph.sections import extract_sections
from hiergraph.tests.fixtures import make_pdf, make_pdf_pages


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


BODY = "This is a fairly long body sentence about relative clauses and movement."


def test_italic_flag_is_emitted(tmp_path):
    import fitz
    pdf = make_pdf(tmp_path/"i.pdf", [("Embedded rcs", 10, False, True)])
    span = fitz.open(str(pdf))[0].get_text("dict")["blocks"][0]["lines"][0]["spans"][0]
    assert span["flags"] & 2


def test_italic_runin_heading_nests_under_numbered(tmp_path):
    pdf = make_pdf(tmp_path/"j.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("Embedded rcs", 10, False, True), (BODY, 10, False),
        ("External rcs", 10, False, True), (BODY, 10, False),
        ("2 Constraints", 10, True), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types", "Constraints"]
    kids = root.children[0].children
    assert [k.title for k in kids] == ["Embedded rcs", "External rcs"]
    assert kids[0].depth == 2 and "movement" in kids[0].body


def test_small_font_numbered_sentence_not_heading(tmp_path):
    pdf = make_pdf(tmp_path/"k.pdf", [
        ("1 Types", 10, True), (BODY, 10, False), (BODY, 10, False),
        ("7 As discussed by Basilico (1996), and below.", 8, False),
        ("7 As discussed by Basilico", 8, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types"]
    assert root.children[0].children == []


def test_repeated_furniture_dropped(tmp_path):
    pages = [[("206 relative clauses", 10, False), ("1 Types" if i == 0 else "More", 10, True),
              (BODY, 10, False)] for i in range(3)]
    pdf = make_pdf_pages(tmp_path/"l.pdf", pages)
    root = extract_sections(str(pdf))
    flat = root.body + " ".join(c.title + c.body for c in root.children)
    assert "206" not in flat
    assert flat.replace("about relative clauses", "").count("relative clauses") == 0


def test_bare_number_joined_with_title(tmp_path):
    pdf = make_pdf(tmp_path/"m.pdf", [
        ("3", 10, True), ("Constraints on the function of np rel", 10, True),
        (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert len(root.children) == 1
    c = root.children[0]
    assert c.number == "3" and c.title == "Constraints on the function of np rel"
    assert not c.title.isdigit()


def test_example_number_line_not_heading(tmp_path):
    pdf = make_pdf(tmp_path/"n.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("(14)", 10, True), ("(6b)", 10, False), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types"]
    assert root.children[0].children == []


def test_italic_gloss_rejected_but_english_runin_kept(tmp_path):
    pdf = make_pdf(tmp_path/"o.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("Embedded rcs", 10, False, True), (BODY, 10, False),
        ("b. ra \u0294it-i \u0294et ha-yeled", 10, False, True),
        ("Ketab-i", 10, False, True),
        ("Ra \u0294it", 10, False, True),
        (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    kids = root.children[0].children
    assert [k.title for k in kids] == ["Embedded rcs"]


def test_prose_with_internal_comma_not_heading(tmp_path):
    pdf = make_pdf(tmp_path/"p.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("However, the clause is long", 10, True),
        ("As shown by Keenan (Keenan 1978) here", 10, True),
        (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types"]
    assert root.children[0].children == []


def test_number_join_not_applied_to_example_prose(tmp_path):
    pdf = make_pdf(tmp_path/"q.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("6", 10, False), ("the bracketed np is the head of the relative clause", 10, False),
        ("In (6b) the bracketed np is the head.", 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types"]
    assert root.children[0].children == []


def test_email_line_not_heading(tmp_path):
    pdf = make_pdf(tmp_path/"r.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("peerat.l_s19@vistec.ac.th", 10, True), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types"]
    assert root.children[0].children == []


def test_run_in_bold_lead_split_from_prose(tmp_path):
    pdf = make_pdf(tmp_path/"s.pdf", [
        ("Paper title", 18, True),
        ("Abstract", 14, True), (BODY, 10, False),
        ("Overview. We first fine-tune the model on data.", 10, True),
        (BODY, 10, False),
        ("Setup . We used the Wikipedia data for training.", 10, True),
    ])
    root = extract_sections(str(pdf))
    assert root.children[0].title == "Abstract"
    kids = root.children[0].children
    assert [k.title for k in kids] == ["Overview", "Setup"]
    assert kids[0].body.startswith("We first fine-tune the model on data.")
    assert "Wikipedia" in kids[1].body


def test_bare_tokens_not_headings(tmp_path):
    pdf = make_pdf(tmp_path/"t.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("2.2", 10, True), ("A", 10, True), ("IV", 10, True), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types"]
    assert root.children[0].children == []


def test_plain_multiword_heading_unaffected(tmp_path):
    pdf = make_pdf(tmp_path/"u.pdf", [
        ("Paper title", 18, True),
        ("Bootstrapping Mention Detection", 14, True), (BODY, 10, False),
        ("Entity Typing Score", 10, True), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert root.children[0].title == "Bootstrapping Mention Detection"
    assert root.children[0].children[0].title == "Entity Typing Score"


def test_bare_chapter_number_not_node_or_root_title(tmp_path):
    pdf = make_pdf(tmp_path/"v.pdf", [
        ("4", 20, True), ("Relative clauses", 14, True), (BODY, 10, False),
        ("Marking", 12, True), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))

    def titles(n):
        return [n.title] + [t for c in n.children for t in titles(c)]
    assert "4" not in titles(root)
    assert root.title != "4"
    assert "Relative clauses" in titles(root) and "Marking" in titles(root)


def test_appendix_labels_dropped(tmp_path):
    pdf = make_pdf(tmp_path/"w.pdf", [
        ("1 Types", 10, True), (BODY, 10, False),
        ("A.1", 10, True), (BODY, 10, False), ("A.2", 10, True), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Types"]
    assert root.children[0].children == []


def test_run_in_with_stray_fragment(tmp_path):
    pdf = make_pdf(tmp_path/"x.pdf", [
        ("Paper title", 18, True), ("Abstract", 14, True), (BODY, 10, False),
        ("Foo bar baz . It is noteworthy that this holds in general.", 10, True),
        (BODY, 10, False),
        ("Unlabelled entity mentions in MEL datasets . It", 10, True), (BODY, 10, False),
    ])
    root = extract_sections(str(pdf))
    kids = root.children[0].children
    assert [k.title for k in kids] == ["Foo bar baz", "Unlabelled entity mentions in MEL datasets"]


def test_page0_affiliation_dropped_later_page_kept(tmp_path):
    pages = [
        [("Paper title", 18, True), ("Amazon", 10, True), ("Abstract", 14, True), (BODY, 10, False)],
        [("Marking", 10, False, True), (BODY, 10, False)],
    ]
    pdf = make_pdf_pages(tmp_path/"y.pdf", pages)
    root = extract_sections(str(pdf))
    assert [c.title for c in root.children] == ["Abstract"]
    assert root.children[0].children[0].title == "Marking"
