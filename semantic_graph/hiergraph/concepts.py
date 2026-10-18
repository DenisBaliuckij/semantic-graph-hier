"""Concept mining: section body text -> salience-scored concept terms."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .sections import Section

_DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "its",
                "their", "our", "his", "her", "my", "your", "some", "any",
                "each", "every", "such"}


# Generic academic boilerplate; only dropped when it is the whole term.
ACADEMIC_STOPWORDS = frozenset({
    "example", "examples", "chapter", "section", "sections", "table", "figure",
    "figures", "page", "pages", "eg", "ie", "cf", "etc", "al", "et", "paper",
    "study", "approach", "following", "above", "below"})


@dataclass
class Concept:
    term: str
    sentence: str
    section_path: tuple[str, ...]
    salience: float


def normalize_term(phrase: str) -> str:
    words = re.sub(r"[^\w\s-]", " ", phrase.lower()).split()
    while words and words[0] in _DETERMINERS:
        words.pop(0)
    term = " ".join(words)
    return term if len(term) >= 3 else ""


def _walk(node: Section, path: tuple[str, ...]):
    path = path + (node.title,)
    yield node, path
    for child in node.children:
        yield from _walk(child, path)


def extract_concepts(root: Section, phrase_fn, max_per_section: int = 8,
                     min_salience: float = 1.0) -> list[Concept]:
    """Salience = phrase rate in its section / phrase rate across the article."""
    per_section = []  # (path, Counter, {term: first sentence})
    for node, path in _walk(root, ()):
        if not node.body.strip():
            continue
        counts: Counter = Counter()
        sents: dict[str, str] = {}
        for phrase, sentence in phrase_fn(node.body):
            term = normalize_term(phrase)
            if not term or term in ACADEMIC_STOPWORDS or not sentence or not sentence.strip():
                continue
            counts[term] += 1
            sents.setdefault(term, sentence)
        if counts:
            per_section.append((path, counts, sents))

    article: Counter = Counter()
    for _, counts, _ in per_section:
        article.update(counts)
    article_total = sum(article.values())

    out: list[Concept] = []
    for path, counts, sents in per_section:
        sec_total = sum(counts.values())
        scored = [(c / sec_total / (article[t] / article_total), t)
                  for t, c in counts.items()]
        scored.sort(key=lambda x: (-x[0], -counts[x[1]], x[1]))
        for sal, term in scored[:max_per_section]:
            if sal >= min_salience:
                out.append(Concept(term, sents[term], path, sal))
    return out


def spacy_phrase_fn(nlp):
    """Closure over a spaCy pipeline: yields (noun_chunk text, sentence text)."""
    def fn(text: str):
        doc = nlp(text)
        return [(nc.text, nc.sent.text.strip()) for nc in doc.noun_chunks]
    return fn
