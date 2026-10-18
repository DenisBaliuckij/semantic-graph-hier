"""Shared test fixtures for the hiergraph package."""
from pathlib import Path

import fitz


def _font(bold, italic):
    return {(False, False): "helv", (True, False): "hebo",
            (False, True): "heit", (True, True): "hebi"}[(bool(bold), bool(italic))]


def make_pdf_pages(path, pages):
    """pages: list of block lists; block = (text, fontsize, bold[, italic])."""
    doc = fitz.open()
    for blocks in pages:
        page = doc.new_page()
        y = 60
        for b in blocks:
            text, size, bold = b[:3]
            italic = b[3] if len(b) > 3 else False
            page.insert_text((50, y), text, fontsize=size,
                             fontname=_font(bold, italic))
            y += size * 1.8
    path = Path(path)
    doc.save(str(path))
    doc.close()
    return path


def make_pdf(path, blocks):
    """Render blocks [(text, fontsize, bold[, italic])] top-to-bottom, one page
    (overflow continues on further pages)."""
    pages, cur, y = [], [], 60
    for b in blocks:
        if y > 780:
            pages.append(cur)
            cur, y = [], 60
        cur.append(b)
        y += b[1] * 1.8
    pages.append(cur)
    return make_pdf_pages(path, pages)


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
