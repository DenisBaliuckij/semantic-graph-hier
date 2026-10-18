import json

from graphlib_semgraph import build_graph, make_label

SRC = "doc_embeddings.jsonl"
OUT = "graph_data.json"
K = 6  # neighbors per node
MIN_CLUSTER_SIZE = 8  # clusters smaller than this fold into "Other"

records = []
with open(SRC, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

texts = [r["text"] for r in records]
edges, degree, cluster_of, cluster_labels, n_raw_communities = build_graph(
    records, texts, K, MIN_CLUSTER_SIZE
)

nodes_out = []
for i, r in enumerate(records):
    text = r["text"]
    doc_id = r.get("doc_id", str(i))
    nodes_out.append(
        {
            "id": i,
            "label": make_label(text),
            "text": text,
            "cluster": cluster_of.get(i, -1),
            "degree": degree.get(i, 0),
            "meta": doc_id[:8],
        }
    )

edges_out = [{"source": i, "target": j, "weight": round(w, 4)} for (i, j), w in edges.items()]

data = {
    "nodes": nodes_out,
    "edges": edges_out,
    "clusters": [
        {"id": cid, "label": cluster_labels[cid], "size": sum(1 for n in nodes_out if n["cluster"] == cid)}
        for cid in sorted(cluster_labels)
    ],
    "meta": {
        "granularity": "per-document (one snippet per arxiv .tex source)",
        "branch": "A (contrastive finetune, artifacts/simcse_en)",
        "embedding_dim": len(records[0]["embedding"]),
        "k": K,
        "num_nodes": len(records),
        "num_edges": len(edges_out),
        "num_clusters": len(cluster_labels),
        "num_raw_communities": n_raw_communities,
    },
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)

print(json.dumps(data["meta"], indent=2))
