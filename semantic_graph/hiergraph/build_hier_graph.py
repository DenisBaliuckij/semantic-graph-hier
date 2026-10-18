"""Assemble strict / seeded hierarchy graphs for the renderer."""
from __future__ import annotations

import hashlib

from .attach import cross_links, grow_branches, headings, score_attachments
from .concepts import Concept
from .embedding import Embedder
from .sections import Section


def _sid(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()[:12]


def _heading_id(path: tuple[str, ...]) -> str:
    return "h_" + _sid(*path)


def build_graph(root: Section, concepts: list[Concept], embedder: Embedder,
                mode: str, attach_threshold: float = 0.15,
                cross_threshold: float = 0.55, cross_cap: int = 3) -> dict:
    if mode not in ("strict", "seeded"):
        raise ValueError(f"mode must be 'strict' or 'seeded', got {mode!r}")
    nodes: list[dict] = []
    tree_edges: list[tuple[str, str]] = []
    seen_ids: set[str] = set()

    def uniq(base: str) -> str:
        nid, n = base, 1
        while nid in seen_ids:
            n += 1
            nid = f"{base}~{n}"
        seen_ids.add(nid)
        return nid

    path_id: dict[tuple[str, ...], str] = {}  # first heading id per path

    def walk(sec: Section, path: tuple[str, ...], parent_id):
        path = path + (sec.title,)
        hid = uniq(_heading_id(path))
        path_id.setdefault(path, hid)
        nodes.append({"id": hid, "label": sec.title, "full": " > ".join(path),
                      "kind": "heading", "parent": parent_id,
                      "depth": len(path) - 1, "sentence": ""})
        if parent_id is not None:
            tree_edges.append((parent_id, hid))
        for ch in sec.children:
            walk(ch, path, hid)
        return hid

    root_id = walk(root, (), None)
    num_headings = len(list(headings(root)))

    by_term: dict[str, Concept] = {}
    for c in concepts:
        by_term.setdefault(c.term, c)
    # single embedding pass shared by placement and the seeded split
    scored = score_attachments(root, list(by_term.values()), embedder)

    placement: dict[str, tuple[str, ...]] = {}
    unattached: list[Concept] = []
    for term, (hpath, score) in scored.items():
        if mode == "seeded" and score < attach_threshold:
            unattached.append(by_term[term])
        else:
            placement[term] = hpath

    term_node: dict[str, str] = {}

    def add_concept(c: Concept, parent_id: str, kind: str, depth: int, nid: str):
        nodes.append({"id": nid, "label": c.term, "full": c.term, "kind": kind,
                      "parent": parent_id, "depth": depth, "sentence": c.sentence})
        tree_edges.append((parent_id, nid))
        term_node[c.term] = nid

    for term, hpath in placement.items():
        c = by_term[term]
        add_concept(c, path_id[hpath], "concept", len(hpath),
                    uniq("c_" + _sid(*c.section_path, term)))

    if mode == "seeded" and unattached:
        for br in grow_branches(unattached, embedder):
            bid = uniq("g_" + _sid(br.label, br.label))
            nodes.append({"id": bid, "label": br.label, "full": br.label,
                          "kind": "grown", "parent": root_id, "depth": 1,
                          "sentence": ""})
            tree_edges.append((root_id, bid))
            term_node.setdefault(br.label, bid)
            for c in br.concepts:
                if c.term == br.label:
                    continue
                add_concept(c, bid, "grown", 2, uniq("g_" + _sid(br.label, c.term)))

    cross_edges = []
    placed = [by_term[t] for t in term_node if t in by_term]
    for a, b, w in cross_links(placed, embedder, threshold=cross_threshold,
                            max_per_node=cross_cap):
        if a in term_node and b in term_node:
            cross_edges.append((term_node[a], term_node[b], w))

    assert len({n["id"] for n in nodes}) == len(nodes), "duplicate node ids"
    meta = {"mode": mode,
            "model": getattr(embedder, "model_name", None),
            "num_nodes": len(nodes),
            "num_edges": len(tree_edges) + len(cross_edges),
            "num_headings": num_headings,
            "num_concepts": sum(n["kind"] == "concept" for n in nodes),
            "num_grown": sum(n["kind"] == "grown" for n in nodes)}
    return {"nodes": nodes, "tree_edges": tree_edges,
            "cross_edges": cross_edges, "meta": meta}
