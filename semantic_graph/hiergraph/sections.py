"""Section-tree extraction from an article PDF.

Detection order: PDF TOC -> font-size tiers (+ numbering) -> numbered-heading
regex -> single root holding all text as body.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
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
    italic: bool = False
    joined: bool = False
    y0: float = 0.0
    page_h: float = 842.0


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
                tot = sum(len(s["text"].strip()) for s in spans) or 1
                it = sum(len(s["text"].strip()) for s in spans
                         if s["flags"] & 2 or "italic" in s["font"].lower()
                         or "oblique" in s["font"].lower()
                         or s["font"].lower().endswith(("-it", "heit", "tiit")))
                out.append(_Line(text, round(big["size"] * 2) / 2, bold, pno,
                                 italic=it / tot >= 0.6, y0=line["bbox"][1],
                                 page_h=page.rect.height))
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


BARE_NUM_RE = re.compile(r"^\d+(?:\.\d+)*\.?$")


def _drop_furniture(lines: list[_Line]) -> list[_Line]:
    """Drop running headers/footers (same text, digits ignored, on >=3 pages)
    and bare page numbers in the top/bottom page margin."""
    pages: dict[str, set[int]] = {}
    for ln in lines:
        key = _norm(re.sub(r"\d+", " ", ln.text))
        if key:
            pages.setdefault(key, set()).add(ln.page)
    out = []
    for ln in lines:
        key = _norm(re.sub(r"\d+", " ", ln.text))
        if key and len(pages[key]) >= 3:
            continue
        if BARE_NUM_RE.match(ln.text) and (ln.y0 < 0.05 * ln.page_h or ln.y0 > 0.93 * ln.page_h):
            continue
        out.append(ln)
    return out


def _join_numbers(lines: list[_Line]) -> list[_Line]:
    """Merge a bare section number with the title line that follows it."""
    out: list[_Line] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if (SMALL_NUM_RE.match(ln.text) and nxt is not None and nxt.page == ln.page
                and len(nxt.text.split()) <= 8
                and not nxt.text.rstrip().endswith((".", ",", ";", ":"))
                and not nxt.text[:1].islower()
                and not _prose_like(nxt.text)
                and not BARE_NUM_RE.match(nxt.text)):
            out.append(_Line(f"{ln.text.rstrip('.')} {nxt.text}", max(ln.size, nxt.size),
                             ln.bold or nxt.bold, ln.page, italic=False, joined=True,
                             y0=ln.y0, page_h=ln.page_h))
            i += 2
        else:
            out.append(ln)
            i += 1
    return out


EXAMPLE_NUM_RE = re.compile(r"^\(?\d+[a-z]?\)?\.?$")
CITATION_RE = re.compile(r"\([A-Z][^()]*\(?\d{4}[a-z]?\)?[^()]*\)|\(\d{4}[a-z]?\)")
LIST_MARKER_RE = re.compile(r"^[a-z]\.")
SMALL_NUM_RE = re.compile(r"^\d(?:\.\d+){0,2}\.?$")


def _prose_like(text: str) -> bool:
    """Running-prose fragments and example numbers are never headings."""
    t = text.strip()
    if EXAMPLE_NUM_RE.match(t) and not BARE_NUM_RE.match(t):
        return True
    if re.match(r"^\(\d+[a-z]?\)", t):
        return True
    body = t.rstrip(".,;:")
    return bool(re.search(r"[,;:]", body) or CITATION_RE.search(t))


EMAIL_URL_RE = re.compile(
    r"\S+@\S+|://|www\.|[\w-]+(?:\.[\w-]+)*\.(?:com|org|edu|net|gov|io|ac\.[a-z]{2})")
RUN_IN_RE = re.compile(r"^(.{1,80}?)\s*\.\s+(\S.*)$")
ROMAN_RE = re.compile(r"^[IVXLCDM]+$")
APPENDIX_LABEL_RE = re.compile(r"^[A-Za-z]\.?(\d+)?(\.\d+)*$")


def _bare_token(title: str) -> bool:
    t = title.strip().rstrip(".")
    return (not t or bool(BARE_NUM_RE.match(t)) or (len(t) == 1 and t.isalpha())
            or bool(ROMAN_RE.match(t)) or bool(APPENDIX_LABEL_RE.match(t)))


def _split_run_in(text: str) -> tuple[str, str] | None:
    """'Overview . We first ...' -> ('Overview', 'We first ...') or None."""
    m = RUN_IN_RE.match(text)
    if not m:
        return None
    lead, rest = m.group(1).strip(), m.group(2).strip()
    if BARE_NUM_RE.match(lead):
        return None
    # short remainder (e.g. a stray " . It" fragment) is fine for a title-like
    # lead of >=3 words; very short leads need real trailing prose ("Fig. 3.").
    if len(rest.split()) < 3 and len(lead.split()) < 3:
        return None
    return lead, rest


def _is_italic_heading(ln: _Line) -> bool:
    t = ln.text.strip()
    if not (ln.italic and 0 < len(t.split()) <= 8 and len(t) <= 80):
        return False
    if t.endswith((".", ",", ";", ":")) or LIST_MARKER_RE.match(t):
        return False
    if not ("A" <= t[:1] <= "Z") or not t.isascii():
        return False  # object-language forms: non-ASCII / IPA / lowercase start
    if re.search(r"[/=\d]", t) or t.count("-") >= 2:
        return False  # glossing punctuation
    if re.search(r"-[A-Za-z]{1,2}(?:\s|$)", t):
        return False  # hyphenated affix chain such as "Ketab-i"
    return not BARE_NUM_RE.match(t)


def _attach(root: Section, stack: list[Section], sec: Section) -> None:
    while len(stack) > 1 and stack[-1].depth >= sec.depth:
        stack.pop()
    stack[-1].children.append(sec)
    stack.append(sec)


def _join(parts: list[str]) -> str:
    return " ".join(parts).strip()


def _build(lines: list[_Line], heads: dict[int, tuple[int, str | None, str]],
           root_title: str, skip: set[int],
           extra: dict[int, str] | None = None) -> Section:
    """heads: line index -> (depth, number, title)."""
    root = Section(root_title, 0, None, "")
    stack = [root]
    last_struct = root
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
            if d < 0:  # italic run-in: one level below the last structural heading
                sec = Section(title, last_struct.depth + 1, num, "")
            else:
                sec = Section(title, d, num, "")
                last_struct = sec
            _attach(root, stack, sec)
            if extra and i in extra:
                buf.append(extra[i])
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
        if all(_bare_token(lines[i].text) for i in top):
            skip.update(top)  # chapter/volume numbers: dropped, never a title
            big = big[1:]
        elif len(top) == 1 and (len(big) > 1 or not _is_numbered_heading(lines[top[0]].text)):
            skip.add(top[0])
            root_title = lines[top[0]].text
            big = big[1:]
    tier = {s: k + 1 for k, s in enumerate(big)}
    # One depth scheme: larger-than-body font tiers take depth 1..len(big);
    # body-size headings (numbered or bold) nest below them at
    # len(big) + numbering level (bold unnumbered = level 1).
    offset = len(big)

    heads: dict[int, tuple[int, str | None, str]] = {}
    extra: dict[int, str] = {}
    for i, ln in enumerate(lines):
        if i in skip or EMAIL_URL_RE.search(ln.text):
            continue
        if ln.bold or ln.size in tier:  # possible run-in heading glued to prose
            ri = _split_run_in(ln.text)
            if ri is not None:
                lead, rest = ri
                if len(lead.split()) > 8 or _prose_like(lead):
                    continue
                ln = replace(ln, text=lead)
                extra[i] = rest
        if len(ln.text) > MAX_HEADING_LEN:
            continue
        if _prose_like(ln.text):
            extra.pop(i, None)
            continue
        if ln.size < body_size:  # footnotes / small print are never headings
            extra.pop(i, None)
            continue
        larger = ln.size in tier
        numbered = _is_numbered_heading(
            ln.text, strict=not (larger or ln.bold or ln.joined))
        num, rest = _split_number(ln.text) if numbered else (None, ln.text)
        cand = None
        if larger:
            cand = (tier[ln.size], num, rest)
        elif numbered:
            cand = (offset + num.count(".") + 1, num, rest)
        elif ln.bold and ln.size == body_size and not ln.text.rstrip().endswith((".", ",", ";")):
            cand = (offset + 1, None, ln.text)
        elif _is_italic_heading(ln):
            cand = (-1, None, ln.text.strip())
        if cand is not None and not _bare_token(cand[2]):
            heads[i] = cand
        else:
            extra.pop(i, None)
    # Title-page furniture (authors / affiliations): on page 0 only, short
    # candidates before the first Abstract/Introduction heading.
    anchors = [i for i, (d, num, t) in heads.items()
               if _norm(t) in ("abstract", "introduction")]
    if anchors:
        first = min(anchors)
        for i in [i for i in heads if i < first and lines[i].page == 0
                  and len(heads[i][2].split()) <= 3]:
            del heads[i]
            extra.pop(i, None)
    if not heads:
        return None
    return _build(lines, heads, root_title, skip, extra)


def extract_sections(pdf_path: str) -> Section:
    doc = fitz.open(pdf_path)
    try:
        lines = _join_numbers(_drop_furniture(_lines(doc)))
        meta_title = (doc.metadata or {}).get("title") or ""
        first_real = next((ln.text for ln in lines if not _bare_token(ln.text)), None)
        fallback_title = meta_title.strip() or first_real or Path(pdf_path).stem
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
