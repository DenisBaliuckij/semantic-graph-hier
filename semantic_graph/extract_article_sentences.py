"""Stage 1 (host, no ML deps): extract sentences for 10 randomly-sampled
articles (same 369-file pool used to build the corpus), for per-article
semantic graphs (nodes = sentences within one paper)."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "/home/s939/langembed_deploy/langembed/src")
from langembed.data.extract_text import split_sentences, tex_to_text  # noqa: E402

TEX_DIR = Path("/opt/latex/arxiv")
OUT = Path("/home/s939/langembed_deploy/langembed/data/article_sentences_en.jsonl")
SEED = 42
N_ARTICLES = 10
MAX_SENTENCES_PER_ARTICLE = 120
MIN_SENTENCE_CHARS = 25

tex_files = sorted(TEX_DIR.rglob("*.tex"))
random.seed(SEED)
sample = random.sample(tex_files, N_ARTICLES)

n_written = 0
with open(OUT, "w", encoding="utf-8") as f:
    for tex_path in sample:
        try:
            tex = tex_path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            print(f"skip {tex_path}: {exc}")
            continue
        text = tex_to_text(tex)
        sentences = [s.strip() for s in split_sentences(text) if len(s.strip()) >= MIN_SENTENCE_CHARS]
        sentences = sentences[:MAX_SENTENCES_PER_ARTICLE]
        for i, s in enumerate(sentences):
            f.write(
                json.dumps(
                    {"article_id": tex_path.stem, "sent_idx": i, "text": s},
                    ensure_ascii=False,
                )
                + "\n"
            )
            n_written += 1
        print(f"{tex_path.stem}: {len(sentences)} sentences")

print(f"wrote {n_written} sentences across {len(sample)} articles -> {OUT}")
