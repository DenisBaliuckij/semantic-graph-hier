import json
from pathlib import Path

import pytest

from hiergraph import run_pipeline
from hiergraph.run_pipeline import run_article, select_embedder
from hiergraph.tests.fixtures import FakeEmbedder, make_pdf

BLOCKS = [
    ("Reflexive Clauses", 20, True),
    ("1 Position", 14, True),
    ("Embedded clauses appear after the verb. Embedded clauses are common.", 10, False),
    ("2 Finiteness", 14, True),
    ("Tense marks finite verbs. Tense is overt in finite clauses.", 10, False),
]
VECS = {"Position": [1, 0, 0], "Finiteness": [0, 1, 0]}


def stub_phrase_fn(text):
    out = []
    for s in text.split(". "):
        s = s.strip()
        for p in ("embedded clauses", "tense"):
            if s and p in s.lower():
                out.append((p, s))
    return out


def test_run_article_writes_all_outputs(tmp_path):
    pdf = make_pdf(tmp_path / "Andrews.pdf", BLOCKS)
    out = run_article(str(pdf), str(tmp_path / "o"), FakeEmbedder(VECS), stub_phrase_fn)
    for key in ("strict_html", "seeded_html", "compare_html",
                "strict_json", "seeded_json"):
        assert Path(out[key]).exists()
    assert Path(out["strict_html"]).name == "Andrews_strict.html"
    assert Path(out["compare_html"]).name == "Andrews_compare.html"
    g = json.loads(Path(out["strict_json"]).read_text(encoding="utf-8"))
    assert g["meta"]["mode"] == "strict"


def _fake_load_failing_c(calls):
    def fake_load(path):
        calls.append(path)
        if path.endswith("embed_en_c_llm"):
            raise RuntimeError("no such model")
        return "EMB"
    return fake_load


def test_model_load_failure_raises_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(run_pipeline, "load_embedder", _fake_load_failing_c(calls))
    with pytest.raises(RuntimeError):
        select_embedder(None)
    assert calls == [run_pipeline.BRANCH_C_MODEL]


def test_model_load_failure_falls_back_when_allowed(monkeypatch):
    calls = []
    monkeypatch.setattr(run_pipeline, "load_embedder", _fake_load_failing_c(calls))
    emb, chosen_model = select_embedder(None, allow_fallback=True)
    assert emb == "EMB"
    assert chosen_model == run_pipeline.FALLBACK_MODEL
    assert chosen_model.endswith("simcse_en")
    assert len(calls) == 2


def test_run_article_records_model_name(tmp_path):
    pdf = make_pdf(tmp_path / "Andrews.pdf", BLOCKS)
    out = run_article(str(pdf), str(tmp_path / "o"), FakeEmbedder(VECS),
                      stub_phrase_fn, model_name="X")
    for key in ("strict_json", "seeded_json"):
        g = json.loads(Path(out[key]).read_text(encoding="utf-8"))
        assert g["meta"]["model"] == "X"


def test_run_article_forwards_thresholds(tmp_path, monkeypatch):
    seen = []
    real = run_pipeline.build_graph

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(run_pipeline, "build_graph", spy)
    pdf = make_pdf(tmp_path / "Andrews.pdf", BLOCKS)
    run_article(str(pdf), str(tmp_path / "o"), FakeEmbedder(VECS), stub_phrase_fn,
                attach_threshold=0.7, cross_threshold=0.9, cross_cap=1)
    assert all(k["attach_threshold"] == 0.7 and k["cross_threshold"] == 0.9
               and k["cross_cap"] == 1 for k in seen) and len(seen) == 2
