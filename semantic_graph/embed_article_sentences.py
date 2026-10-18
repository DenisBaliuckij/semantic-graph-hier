"""Stage 2 (inside langembed-ml container): embed all sentences for the 10
sampled articles with the same branch-A model used for the pipeline run."""
import json

from sentence_transformers import SentenceTransformer

SRC = "data/article_sentences_en.jsonl"
OUT = "output/en/article_sentence_embeddings.jsonl"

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
                {
                    "article_id": r["article_id"],
                    "sent_idx": r["sent_idx"],
                    "text": r["text"],
                    "embedding": emb.tolist(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

print(f"embedded {len(records)} sentences -> {OUT}")
