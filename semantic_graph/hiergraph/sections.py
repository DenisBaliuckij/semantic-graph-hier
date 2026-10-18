"""Section-tree extraction from an article PDF.

Detection order: PDF TOC -> font-size tiers (+ numbering) -> numbered-heading
regex -> single root holding all text as body.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import fitz

NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")
MAX_HEADING_LEN = 120


@dataclass
class Section:
    title: str
    depth: int
    number: str | None
    body: str
    children: list["Section"] = field(default_factory=list)


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    page: int


def _lines(doc) -> list[_Line]:
    out: list[_Line] = []
    for pno, page in enumerate(doc):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(s["text"].strip() for s in spans)
                big = max(spans, key=lambda s: s["size"])
                bold = bool(big["flags"] & 16) or "bold" in big["font"].lower() \
                    or big["font"].lower().endswith(("-bo", "hebo"))
                out.append(_Line(text, round(big["size"] * 2) / 2, bold, pno))
    return out


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).strip().lower()


def _split_number(text: str) -> tuple[str | None, str]:
    m = NUM_RE.match(text)
    if m:
        return m.group(1), m.group(2).strip()
    return None, text


def _is_numbered_heading(text: str, strict: bool = False) -> bool:
    """Loose: any short numbered line. Strict (plain body-size lines): the number
    must be followed by a capitalised word and the line must be short."""
    if not NUM_RE.match(text) or len(text) > MAX_HEADING_LEN:
        return False
    if text.rstrip().endswith((".", ",", ";")):
        return False
    if strict:
        _, rest = _split_number(text)
        return rest[:1].isupper() and len(rest.split()) <= 8 and len(text) <= 60
    return True


def _attach(root: Section, stack: list[Section], sec: Section) -> None:
    while len(stack) > 1 and stack[-1].depth >= sec.depth:
        stack.pop()
    stack[-1].children.append(sec)
    stack.append(sec)


def _join(parts: list[str]) -> str:
    return " ".join(parts).strip()


def _build(lines: list[_Line], heads: dict[int, tuple[int, str | None, str]],
           root_title: str, skip: set[int]) -> Section:
    """heads: line index -> (depth, number, title)."""
    root = Section(root_title, 0, None, "")
    stack = [root]
    buf: list[str] = []

    def flush():
        stack[-1].body = _join(buf)
        buf.clear()

    for i, ln in enumerate(lines):
        if i in skip:
            continue
        if i in heads:
            flush()
            d, num, title = heads[i]
            _attach(root, stack, Section(title, d, num, ""))
        else:
            buf.append(ln.text)
    flush()
    return root


def _from_toc(doc, lines: list[_Line], toc, title: str) -> Section | None:
    heads: dict[int, tuple[int, str | None, str]] = {}
    cursor = 0
    for lvl, t, page in toc:
        target = _norm(t)
        if not target:
            continue
        for i in range(cursor, len(lines)):
            if lines[i].page < page - 1:
                continue
            if _norm(lines[i].text) == target:
                num, rest = _split_number(t.strip())
                heads[i] = (max(1, lvl), num, rest if num else t.strip())
                cursor = i + 1
                break
    if not heads:
        return None
    return _build(lines, heads, title, set())


def _from_fonts(lines: list[_Line], title: str) -> Section | None:
    if not lines:
        return None
    sizes = Counter()
    for ln in lines:
        sizes[ln.size] += len(ln.text)
    body_size = sizes.most_common(1)[0][0]
    big = sorted({ln.size for ln in lines if ln.size > body_size}, reverse=True)

    skip: set[int] = set()
    root_title = title
    # Title: unique largest-size line when there are at least two larger tiers
    # or when the largest tier appears exactly once.
    if big:
        top = [i for i, ln in enumerate(lines) if ln.size == big[0]]
        if len(top) == 1 and (len(big) > 1 or not _is_numbered_heading(lines[top[0]].text)):
            skip.add(top[0])
            root_title = lines[top[0]].text
            big = big[1:]
    tier = {s: k + 1 for k, s in enumerate(big)}
    # One depth scheme: larger-than-body font tiers take depth 1..len(big);
    # body-size headings (numbered or bold) nest below them at
    # len(big) + numbering level (bold unnumbered = level 1).
    offset = len(big)

    heads: dict[int, tuple[int, str | None, str]] = {}
    for i, ln in enumerate(lines):
        if i in skip or len(ln.text) > MAX_HEADING_LEN:
            continue
        larger = ln.size in tier
        numbered = _is_numbered_heading(ln.text, strict=not (larger or ln.bold))
        num, rest = _split_number(ln.text) if numbered else (None, ln.text)
        if larger:
            heads[i] = (tier[ln.size], num, rest)
        elif numbered:
            heads[i] = (offset + num.count(".") + 1, num, rest)
        elif ln.bold and ln.size == body_size and not ln.text.rstrip().endswith((".", ",", ";")):
            heads[i] = (offset + 1, None, ln.text)
    if not heads:
        return None
    return _build(lines, heads, root_title, skip)


def extract_sections(pdf_path: str) -> Section:
    doc = fitz.open(pdf_path)
    try:
        lines = _lines(doc)
        meta_title = (doc.metadata or {}).get("title") or ""
        fallback_title = meta_title.strip() or (lines[0].text if lines else Path(pdf_path).stem)
        toc = doc.get_toc()
        if toc:
            root = _from_toc(doc, lines, toc, fallback_title)
            if root is not None:
                return root
        root = _from_fonts(lines, fallback_title)
        if root is not None:
            return root
        return Section(fallback_title, 0, None, _join([ln.text for ln in lines]))
    finally:
        doc.close()
