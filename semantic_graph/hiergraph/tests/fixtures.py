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
