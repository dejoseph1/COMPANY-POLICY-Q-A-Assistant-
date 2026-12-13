"""Load the supplied Markdown policies into citable, sentence-sized evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .textutils import concept_names, normalize_text, plain_text

SECTION_RE = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")
TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass(frozen=True)
class Evidence:
    uid: str
    doc_id: str
    section: str
    heading: str
    quote: str
    search_text: str
    order: int
    concepts: frozenset[str] = field(default_factory=frozenset)

    @property
    def locator(self) -> str:
        return f"{self.doc_id}#{self.section}"


@dataclass(frozen=True)
class Section:
    uid: str
    doc_id: str
    section: str
    heading: str
    evidence: tuple[Evidence, ...]
    search_text: str
    concepts: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    raw_text: str
    sections: tuple[Section, ...]


class Corpus:
    def __init__(self, policies_dir: str | Path):
        self.policies_dir = Path(policies_dir)
        if not self.policies_dir.is_dir():
            raise FileNotFoundError(f"Policies directory not found: {self.policies_dir}")

        self.documents: dict[str, Document] = {}
        self.sections: list[Section] = []
        self.evidence: list[Evidence] = []
        self._load()

    def _load(self) -> None:
        paths = sorted(self.policies_dir.glob("*.md"))
        if not paths:
            raise FileNotFoundError(f"No Markdown policy files in {self.policies_dir}")

        for path in paths:
            doc_id = path.stem
            raw_text = path.read_text(encoding="utf-8")
            lines = raw_text.splitlines()
            title = next(
                (match.group(1) for line in lines if (match := TITLE_RE.match(line))),
                doc_id.replace("_", " ").title(),
            )
            sections: list[Section] = []
            current_number: str | None = None
            current_heading: str | None = None
            current_lines: list[str] = []

            def flush() -> None:
                nonlocal current_lines
                if current_number is None or current_heading is None:
                    current_lines = []
                    return
                quotes = self._sentences(current_lines)
                evidence_items: list[Evidence] = []
                for index, quote in enumerate(quotes):
                    search_text = " ".join((title, current_heading, quote))
                    # Evidence-level concepts come from the quote itself.  Using
                    # the section heading here would tag every sentence in a
                    # section with the heading's concept and blur line ranking.
                    concepts = frozenset(concept_names(quote))
                    evidence = Evidence(
                        uid=f"{doc_id}#{current_number}#{index}",
                        doc_id=doc_id,
                        section=current_number,
                        heading=current_heading,
                        quote=quote,
                        search_text=search_text,
                        order=index,
                        concepts=concepts,
                    )
                    evidence_items.append(evidence)
                    self.evidence.append(evidence)
                section_search_text = " ".join(
                    (title, current_heading, current_number, *(e.quote for e in evidence_items))
                )
                section = Section(
                    uid=f"{doc_id}#{current_number}",
                    doc_id=doc_id,
                    section=current_number,
                    heading=current_heading,
                    evidence=tuple(evidence_items),
                    search_text=section_search_text,
                    concepts=frozenset(concept_names(section_search_text)),
                )
                sections.append(section)
                self.sections.append(section)
                current_lines = []

            for line in lines:
                match = SECTION_RE.match(line)
                if match:
                    flush()
                    current_number = match.group(1)
                    current_heading = match.group(2).strip()
                    continue
                if current_number is None:
                    continue
                if not line.strip():
                    continue
                current_lines.append(line.strip())
            flush()

            self.documents[doc_id] = Document(
                doc_id=doc_id,
                title=title,
                raw_text=raw_text,
                sections=tuple(sections),
            )

    @staticmethod
    def _sentences(lines: list[str]) -> list[str]:
        quotes: list[str] = []
        for line in lines:
            # Keep a quote as an exact substring of the source file.  Markdown
            # emphasis stays in the citation; plain_text() is used for answers.
            stripped = re.sub(r"^\s*[-*]\s+", "", line).strip()
            if not stripped:
                continue
            for sentence in SENTENCE_SPLIT_RE.split(stripped):
                sentence = sentence.strip()
                if sentence:
                    quotes.append(sentence)
        return quotes

    def find_evidence(
        self,
        *,
        doc_id: str | None = None,
        section: str | None = None,
        pattern: str | None = None,
    ) -> list[Evidence]:
        regex = re.compile(pattern, flags=re.I) if pattern else None
        return [
            item
            for item in self.evidence
            if (doc_id is None or item.doc_id == doc_id)
            and (section is None or item.section == section)
            and (regex is None or regex.search(plain_text(item.quote)))
        ]

    def validate_quote(self, doc_id: str, quote: str) -> bool:
        document = self.documents.get(doc_id)
        if document is None:
            return False
        return quote in document.raw_text

    def normalized_quote_in_document(self, doc_id: str, quote: str) -> bool:
        """Fallback check mirroring the contract's Markdown/space tolerance."""
        document = self.documents.get(doc_id)
        if document is None:
            return False
        needle = re.sub(r"\s+", " ", plain_text(quote)).strip().lower()
        haystack = re.sub(r"\s+", " ", plain_text(document.raw_text)).strip().lower()
        return needle in haystack
