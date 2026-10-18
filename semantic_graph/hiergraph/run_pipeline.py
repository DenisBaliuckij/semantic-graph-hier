"""End-to-end article runner: PDF -> strict/seeded/compare graph outputs."""
import argparse
import json
import logging
from pathlib import Path

from hiergraph.build_hier_graph import build_graph
from hiergraph.concepts import extract_concepts, spacy_phrase_fn
from hiergraph.embedding import load_embedder
from hiergraph.render import render_compare, render_graph
from hiergraph.sections import extract_sections

log = logging.getLogger("hiergraph.run_pipeline")

BRANCH_C_MODEL = "artifacts/embed_en_c_llm"
FALLBACK_MODEL = "artifacts/simcse_en"


def run_article(pdf, out_dir, embedder, phrase_fn, model_name: str | None = None,
                attach_threshold: float = 0.15, cross_threshold: float = 0.55,
                cross_cap: int = 3) -> dict:
    """Run the whole chain on one PDF; return the written output paths."""
    pdf = Path(pdf)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = pdf.stem

    root = extract_sections(str(pdf))
    concepts = extract_concepts(root, phrase_fn)
    kw = dict(attach_threshold=attach_threshold, cross_threshold=cross_threshold,
              cross_cap=cross_cap)
    strict = build_graph(root, concepts, embedder, mode="strict", **kw)
    seeded = build_graph(root, concepts, embedder, mode="seeded", **kw)
    if model_name is not None:
        strict["meta"]["model"] = model_name
        seeded["meta"]["model"] = model_name

    paths = {
        "strict_html": out / f"{stem}_strict.html",
        "strict_json": out / f"{stem}_strict.json",
        "seeded_html": out / f"{stem}_seeded.html",
        "seeded_json": out / f"{stem}_seeded.json",
        "compare_html": out / f"{stem}_compare.html",
    }
    title = root.title or stem
    paths["strict_html"].write_text(render_graph(strict, title + " (strict)"), encoding="utf-8")
    paths["seeded_html"].write_text(render_graph(seeded, title + " (seeded)"), encoding="utf-8")
    paths["compare_html"].write_text(render_compare(strict, seeded, title), encoding="utf-8")
    for key, graph in (("strict_json", strict), ("seeded_json", seeded)):
        paths[key].write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def select_embedder(model=None, allow_fallback: bool = False):
    """Load the requested (default branch-C) model; return (embedder, model_name).

    A load failure re-raises unless allow_fallback is set, in which case the
    old simcse_en model is used (and reported as the chosen model).
    """
    primary = model or BRANCH_C_MODEL
    try:
        emb = load_embedder(primary)
        log.info("using embedding model %s", primary)
        return emb, primary
    except Exception as exc:
        if not allow_fallback:
            raise
        log.warning("loading %s failed (%s); falling back to %s",
                    primary, exc, FALLBACK_MODEL)
        return load_embedder(FALLBACK_MODEL), FALLBACK_MODEL


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--allow-fallback", action="store_true",
                    help="on model load failure, fall back to the OLD simcse_en")
    ap.add_argument("--attach-threshold", type=float, default=0.15)
    ap.add_argument("--cross-threshold", type=float, default=0.55)
    ap.add_argument("--cross-cap", type=int, default=3)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    import spacy
    embedder, chosen = select_embedder(args.model, args.allow_fallback)
    phrase_fn = spacy_phrase_fn(spacy.load("en_core_web_sm"))
    paths = run_article(args.pdf, args.out_dir, embedder, phrase_fn,
                         model_name=chosen,
                         attach_threshold=args.attach_threshold,
                         cross_threshold=args.cross_threshold,
                         cross_cap=args.cross_cap)
    log.info("owner=%s model=%s outputs=%s", args.owner, chosen, paths)
    return paths


if __name__ == "__main__":
    main()
