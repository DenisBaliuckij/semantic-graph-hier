"""Diff a strict hierarchy graph against the colleague's Andrews target tree."""
from __future__ import annotations

ANDREWS_TARGET: dict = {
    "RC": {
        "position": {
            "embedded": {"external": {}, "internal": {}, "free": {}},
            "adjoined": {},
        },
        "finiteness": {"reduced": {}, "nominalized": {}},
        "constraints": {"islands": {}, "accessibility": {}},
        "NPrel": {
            "marking": {"wh-words": {}, "resumptive pronouns": {}},
            "processes": {"movement": {}, "omission": {}},
        },
    }
}


def _norm(label: str) -> str:
    return " ".join(label.lower().split())


def _flatten(tree: dict) -> list[str]:
    out: list[str] = []
    for name, sub in tree.items():
        out.append(_norm(name))
        out.extend(_flatten(sub))
    return out


def diff_to_target(graph: dict, target: dict) -> dict:
    target_labels = _flatten(target)
    graph_labels = {_norm(n["label"]) for n in graph.get("nodes", [])}
    target_set = set(target_labels)
    return {
        "present": [t for t in target_labels if t in graph_labels],
        "missing": [t for t in target_labels if t not in graph_labels],
        "extra": sorted(graph_labels - target_set),
    }
