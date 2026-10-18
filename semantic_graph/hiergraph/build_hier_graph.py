"""Assemble strict / seeded hierarchy graphs for the renderer."""
from __future__ import annotations

import hashlib

from .attach import (attach_concepts, concept_text, cross_links, grow_branches,
                     heading_text, _headings)
from .concepts import Concept
from .embedding import Embedder, cosine
from .sections import Section


def _sid(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()[:12]


def _heading_id(path: tuple[str, ...]) -> str:
    return "h_" + _sid(*path)


def build_graph(root: Section, concepts: list[Concept], embedder: Embedder,
                mode: str, attach_threshold: float = 0.15) -> dict:
    if mode not in ("strict", "seeded"):
        raise ValueError(f"mode must be 'strict' or 'seeded', got {mode!r}")
    nodes: list[dict] = []
    tree_edges: list[tuple[str, str]] = []

    allh = list(_headings(root))
    for path, sec in allh:
        nodes.append({"id": _heading_id(path), "label": sec.title,
                      "full": " > ".join(path), "kind": "heading",
                      "parent": _heading_id(path[:-1]) if len(path) > 1 else None,
                      "depth": len(path) - 1, "sentence": ""})
        if len(path) > 1:
            tree_edges.append((_heading_id(path[:-1]), _heading_id(path)))
    root_id = _heading_id(allh[0][0])

    by_term: dict[str, Concept] = {}
    for c in concepts:
        by_term.setdefault(c.term, c)
    placement = attach_concepts(root, list(by_term.values()), embedder)

    # similarity floor: split attached vs unattached (seeded only)
    unattached: list[Concept] = []
    if mode == "seeded" and placement:
        cands = allh[1:] or allh
        terms = list(placement)
        h_emb = embedder.encode([heading_text(s) for _, s in cands])
        c_emb = embedder.encode([concept_text(by_term[t]) for t in terms])
        best = cosine(c_emb, h_emb).max(axis=1)
        for t, b in zip(terms, best):
            if b < attach_threshold:
                unattached.append(by_term[t])
        for c in unattached:
            del placement[c.term]

    term_node: dict[str, str] = {}

    def add_concept(c: Concept, parent_id: str, kind: str, depth: int, nid: str):
        nodes.append({"id": nid, "label": c.term, "full": c.term, "kind": kind,
                      "parent": parent_id, "depth": depth, "sentence": c.sentence})
        tree_edges.append((parent_id, nid))
        term_node[c.term] = nid

    depth_of = {p: len(p) - 1 for p, _ in allh}
    for term, hpath in placement.items():
        c = by_term[term]
        add_concept(c, _heading_id(hpath), "concept", depth_of[hpath] + 1,
                    "c_" + _sid(*c.section_path, term))

    num_grown = 0
    if mode == "seeded" and unattached:
        for br in grow_branches(unattached, embedder):
            bid = "g_" + _sid(br.label, br.label)
            nodes.append({"id": bid, "label": br.label, "full": br.label,
                          "kind": "grown", "parent": root_id, "depth": 1,
                          "sentence": ""})
            tree_edges.append((root_id, bid))
            term_node.setdefault(br.label, bid)
            for c in br.concepts:
                if c.term == br.label:
                    continue
                add_concept(c, bid, "grown", 2, "g_" + _sid(br.label, c.term))
            num_grown += 1 + sum(c.term != br.label for c in br.concepts)

    cross_edges = []
    placed = [by_term[t] for t in term_node if t in by_term]
    for a, b, w in cross_links(placed, embedder):
        if a in term_node and b in term_node:
            cross_edges.append((term_node[a], term_node[b], w))

    meta = {"mode": mode,
            "model": getattr(embedder, "model_name", None),
            "num_nodes": len(nodes),
            "num_edges": len(tree_edges) + len(cross_edges),
            "num_headings": len(allh),
            "num_concepts": sum(n["kind"] == "concept" for n in nodes),
            "num_grown": num_grown}
    return {"nodes": nodes, "tree_edges": tree_edges,
            "cross_edges": cross_edges, "meta": meta}
