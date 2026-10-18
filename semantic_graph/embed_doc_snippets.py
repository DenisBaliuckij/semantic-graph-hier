"""Stage 2 (inside langembed-ml container): embed one snippet per document
with the same branch-A model (artifacts/simcse_en) used for the pipeline run."""
import json

from sentence_transformers import SentenceTransformer

SRC = "data/doc_snippets_en.jsonl"
OUT = "output/en/doc_embeddings.jsonl"

records = []
with open(SRC, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

model = SentenceTransformer("artifacts/simcse_en")
texts = [r["text"] for r in records]
embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

with open(OUT, "w", encoding="utf-8") as f:
    for r, emb in zip(records, embeddings):
        f.write(
            json.dumps(
                {"doc_id": r["doc_id"], "text": r["text"], "embedding": emb.tolist()},
                ensure_ascii=False,
            )
            + "\n"
        )

print(f"embedded {len(records)} documents -> {OUT}")
