"""Attach concepts to headings, cross-link concepts, grow seeded branches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .concepts import Concept, _normalize
from .embedding import Embedder, cosine
from .sections import Section


@dataclass
class Branch:
    label: str
    concepts: list[Concept]


def _headings(node: Section, path: tuple[str, ...] = ()):
    path = path + (node.title,)
    yield path, node
    for child in node.children:
        yield from _headings(child, path)


def attach_concepts(root: Section, concepts: list[Concept], embedder: Embedder,
                    drop_if_heading: bool = True) -> dict[str, tuple[str, ...]]:
    """Map concept term -> path of the most similar heading (root excluded
    unless it is the only heading)."""
    allh = list(_headings(root))
    cands = allh[1:] or allh
    titles = {_normalize(n.title) or n.title.lower().strip() for _, n in allh}
    kept = [c for c in concepts
            if not (drop_if_heading and c.term.lower().strip() in titles)]
    if not kept:
        return {}
    h_emb = embedder.encode([n.title for _, n in cands])
    c_emb = embedder.encode([c.term for c in kept])
    best = cosine(c_emb, h_emb).argmax(axis=1)
    return {c.term: cands[int(i)][0] for c, i in zip(kept, best)}


def cross_links(nodes: list[str], embedder: Embedder, threshold: float = 0.55,
                max_per_node: int = 3,
                branch_of: dict[str, tuple[str, ...]] | None = None
                ) -> list[tuple[str, str, float]]:
    """Similarity edges above threshold, each node limited to max_per_node.
    If branch_of is given, pairs sharing the same heading are skipped."""
    n = len(nodes)
    if n < 2:
        return []
    sim = cosine(embedder.encode(list(nodes)), embedder.encode(list(nodes)))
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim[i, j])
            if w < threshold:
                continue
            if branch_of and branch_of.get(nodes[i]) is not None \
                    and branch_of.get(nodes[i]) == branch_of.get(nodes[j]):
                continue
            cand.append((w, i, j))
    cand.sort(key=lambda t: -t[0])
    deg = [0] * n
    out = []
    for w, i, j in cand:
        if deg[i] < max_per_node and deg[j] < max_per_node:
            deg[i] += 1
            deg[j] += 1
            out.append((nodes[i], nodes[j], w))
    return out


def grow_branches(unattached: list[Concept], embedder: Embedder,
                  min_cluster: int = 2, k: int = 3) -> list[Branch]:
    """Greedy-modularity clusters over the kNN graph; label = top-salience term."""
    import networkx as nx
    n = len(unattached)
    if n < max(min_cluster, 2):
        return []
    emb = embedder.encode([c.term for c in unattached])
    sim = cosine(emb, emb)
    np.fill_diagonal(sim, -np.inf)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n):
        for j in np.argsort(-sim[i])[:k]:
            if sim[i, j] > 0:
                g.add_edge(i, int(j), weight=float(sim[i, j]))
    comms = nx.algorithms.community.greedy_modularity_communities(g, weight="weight")
    out = []
    for comm in comms:
        members = [unattached[i] for i in sorted(comm)]
        if len(members) < min_cluster:
            continue
        top = max(members, key=lambda c: c.salience)
        out.append(Branch(label=top.term, concepts=members))
    return out
