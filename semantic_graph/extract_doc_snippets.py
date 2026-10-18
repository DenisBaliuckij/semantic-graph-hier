"""Stage 1 (host, no ML deps): one representative text snippet per arxiv .tex
source document, for building a per-document (not per-paragraph) semantic
graph over the full converted corpus.

Snippets start at the abstract (not the title/author/affiliation block),
since that block dominates the first ~500 chars of raw extracted text and
carries little topical signal."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/s939/langembed_deploy/langembed/src")
from langembed.data.extract_text import tex_to_text  # noqa: E402

TEX_DIR = Path("/opt/latex/arxiv")
OUT = Path("/home/s939/langembed_deploy/langembed/data/doc_snippets_en.jsonl")
SNIPPET_CHARS = 700
ABSTRACT_SEARCH_WINDOW = 3000

tex_files = sorted(TEX_DIR.rglob("*.tex"))
print(f"found {len(tex_files)} .tex files")

n_written = 0
n_abstract_found = 0
with open(OUT, "w", encoding="utf-8") as f:
    for tex_path in tex_files:
        try:
            tex = tex_path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            print(f"skip {tex_path}: {exc}")
            continue
        text = " ".join(tex_to_text(tex).split())
        if len(text) < 40:
            continue
        m = re.search(r"\babstract\b", text[:ABSTRACT_SEARCH_WINDOW], flags=re.IGNORECASE)
        start = m.end() if m else 0
        if m:
            n_abstract_found += 1
        snippet = text[start : start + SNIPPET_CHARS].strip()
        if len(snippet) < 40:
            snippet = text[:SNIPPET_CHARS]
        f.write(json.dumps({"doc_id": tex_path.stem, "text": snippet}, ensure_ascii=False) + "\n")
        n_written += 1

print(f"wrote {n_written} doc snippets ({n_abstract_found} started at 'abstract') -> {OUT}")
