"""Thin embedding abstraction; GPU-free at import time."""
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return array of shape (len(texts), dim)."""
        ...


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity, shape (len(a), len(b)); zero-norm safe."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    na[na == 0] = 1e-9
    nb[nb == 0] = 1e-9
    return (a / na) @ (b / nb).T


class STEmbedder:
    def __init__(self, model):
        self._model = model

    def encode(self, texts: list[str]) -> np.ndarray:
        out = self._model.encode(list(texts))
        return np.atleast_2d(np.asarray(out, dtype=np.float64))


def load_embedder(model_path: str) -> Embedder:
    from sentence_transformers import SentenceTransformer  # lazy import
    emb = STEmbedder(SentenceTransformer(model_path))
    emb.model_name = model_path
    return emb
