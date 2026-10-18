"""Attach concepts to headings, cross-link concepts, grow seeded branches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .concepts import Concept, normalize_term
from .embedding import Embedder, cosine
from .sections import Section


@dataclass
class Branch:
    label: str
    concepts: list[Concept]


def concept_text(c: Concept) -> str:
    """Contextual string a concept is embedded as (term in its sentence)."""
    return f"{c.term}: {c.sentence}"


def heading_text(section: Section) -> str:
    """Contextual string a heading is embedded as (title + first body sentence)."""
    body = section.body.strip()
    first = body.split(". ")[0].strip() if body else ""
    return f"{section.title}: {first}" if first else section.title


def center(V: np.ndarray) -> np.ndarray:
    """Mean-center rows (counters embedding anisotropy); <2 rows unchanged."""
    V = np.asarray(V, dtype=np.float64)
    if len(V) < 2:
        return V
    return V - V.mean(axis=0, keepdims=True)


_center = center  # alias: `center` is also a keyword argument name below


def headings(node: Section, path: tuple[str, ...] = ()):
    path = path + (node.title,)
    yield path, node
    for child in node.children:
        yield from headings(child, path)


def score_attachments(root: Section, concepts: list[Concept], embedder: Embedder,
                      drop_if_heading: bool = True, center: bool = True
                      ) -> dict[str, tuple[tuple[str, ...], float]]:
    """Map concept term -> (path of the most similar heading, its cosine).
    Root is excluded unless it is the only heading. Single embedding pass."""
    allh = list(headings(root))
    cands = allh[1:] or allh
    titles = {normalize_term(n.title) for _, n in allh} - {""}
    kept = [c for c in concepts
            if not (drop_if_heading and normalize_term(c.term) in titles)]
    if not kept:
        return {}
    h_emb = embedder.encode([heading_text(n) for _, n in cands])
    c_emb = embedder.encode([concept_text(c) for c in kept])
    if center:  # one combined mean over headings + concepts
        both = _center(np.vstack([h_emb, c_emb]))
        h_emb, c_emb = both[:len(h_emb)], both[len(h_emb):]
    sim = cosine(c_emb, h_emb)
    best = sim.argmax(axis=1)
    return {c.term: (cands[int(i)][0], float(sim[k, int(i)]))
            for k, (c, i) in enumerate(zip(kept, best))}


def attach_concepts(root: Section, concepts: list[Concept], embedder: Embedder,
                    drop_if_heading: bool = True, center: bool = True
                    ) -> dict[str, tuple[str, ...]]:
    """Map concept term -> path of the most similar heading."""
    return {t: p for t, (p, _) in score_attachments(
        root, concepts, embedder, drop_if_heading, center).items()}


def cross_links(concepts: list[Concept], embedder: Embedder,
                threshold: float = 0.55, max_per_node: int = 3,
                center: bool = True) -> list[tuple[str, str, float]]:
    """Similarity edges (term_a, term_b, weight) above threshold between
    concepts in different branches (differing section_path), each concept
    limited to max_per_node links."""
    n = len(concepts)
    if n < 2:
        return []
    emb = embedder.encode([concept_text(c) for c in concepts])
    if center:
        emb = _center(emb)
    sim = cosine(emb, emb)
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim[i, j])
            if w < threshold:
                continue
            pi, pj = concepts[i].section_path, concepts[j].section_path
            if pi and pi == pj:
                continue
            cand.append((w, i, j))
    cand.sort(key=lambda t: -t[0])
    deg = [0] * n
    out = []
    for w, i, j in cand:
        if deg[i] < max_per_node and deg[j] < max_per_node:
            deg[i] += 1
            deg[j] += 1
            out.append((concepts[i].term, concepts[j].term, w))
    return out


def grow_branches(unattached: list[Concept], embedder: Embedder,
                  min_cluster: int = 2, k: int = 3) -> list[Branch]:
    """Greedy-modularity clusters over the kNN graph; label = top-salience term."""
    import networkx as nx
    n = len(unattached)
    if n < max(min_cluster, 2):
        return []
    emb = embedder.encode([concept_text(c) for c in unattached])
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
