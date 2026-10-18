"""Shared test fixtures for the hiergraph package."""
from pathlib import Path

import fitz


def make_pdf(path, blocks):
    """Render blocks [(text, fontsize, bold)] top-to-bottom into a PDF."""
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    for text, size, bold in blocks:
        if y > 780:
            page = doc.new_page()
            y = 60
        page.insert_text((50, y), text, fontsize=size,
                         fontname="hebo" if bold else "helv")
        y += size * 1.8
    path = Path(path)
    doc.save(str(path))
    doc.close()
    return path


class FakeEmbedder:
    """Deterministic embedder: known text -> fixed vector, unknown -> zeros."""

    def __init__(self, table):
        import numpy as np
        self._np = np
        self.table = {k: list(v) for k, v in table.items()}
        self.dim = len(next(iter(self.table.values()))) if self.table else 0

    def encode(self, texts):
        np = self._np
        rows = [self.table.get(t, [0.0] * self.dim) for t in texts]
        return np.array(rows, dtype=np.float64).reshape(len(texts), self.dim)
