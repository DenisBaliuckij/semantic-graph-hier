import json
from collections import defaultdict

from graphlib_semgraph import build_graph, make_label, pick_title

SRC = "article_sentence_embeddings.jsonl"
OUT = "article_graphs_data.json"
K = 5  # neighbors per node (smaller than corpus graph: ~120 sentences per article)
MIN_CLUSTER_SIZE = 8

records = []
with open(SRC, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

by_article = defaultdict(list)
for r in records:
    by_article[r["article_id"]].append(r)

articles_out = []
for article_id, recs in by_article.items():
    recs = sorted(recs, key=lambda r: r["sent_idx"])
    texts = [r["text"] for r in recs]
    edges, degree, cluster_of, cluster_labels, n_raw_communities = build_graph(
        recs, texts, K, MIN_CLUSTER_SIZE
    )

    nodes_out = []
    for i, r in enumerate(recs):
        text = r["text"]
        nodes_out.append(
            {
                "id": i,
                "label": make_label(text),
                "text": text,
                "cluster": cluster_of.get(i, -1),
                "degree": degree.get(i, 0),
                "meta": f"sentence {r['sent_idx'] + 1}/{len(recs)}",
            }
        )

    edges_out = [{"source": i, "target": j, "weight": round(w, 4)} for (i, j), w in edges.items()]

    # best-effort title for the dropdown label: skip PDF->LaTeX running-header
    # lines (journal masthead, "PREPRINT VERSION", volume/page) that sometimes
    # precede the real title in the extracted text
    title = pick_title(texts, n=90)

    articles_out.append(
        {
            "article_id": article_id,
            "title": title,
            "nodes": nodes_out,
            "edges": edges_out,
            "clusters": [
                {
                    "id": cid,
                    "label": cluster_labels[cid],
                    "size": sum(1 for n in nodes_out if n["cluster"] == cid),
                }
                for cid in sorted(cluster_labels)
            ],
            "meta": {
                "granularity": "per-sentence (single article)",
                "branch": "A (contrastive finetune, artifacts/simcse_en)",
                "embedding_dim": len(recs[0]["embedding"]),
                "k": K,
                "num_nodes": len(recs),
                "num_edges": len(edges_out),
                "num_clusters": len(cluster_labels),
                "num_raw_communities": n_raw_communities,
            },
        }
    )

data = {"articles": articles_out}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)

for a in articles_out:
    print(a["article_id"], "-", a["meta"]["num_nodes"], "nodes,", a["meta"]["num_clusters"], "clusters")
