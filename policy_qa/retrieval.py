"""Hybrid section/evidence retrieval over the in-memory sparse vector index."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from .documents import Corpus, Evidence, Section
from .textutils import (
    UNSUPPORTED_TOPIC_CONCEPTS,
    concept_names,
    content_words,
    normalize_text,
)
from .vector_store import Scored, SparseVectorIndex

CLAUSE_SPLIT_RE = re.compile(
    r",?\s+and\s+(?=(?:who|what|when|where|why|how|which|is|are|can|do|does|should|will|would)\b)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedSection:
    section: Section
    score: float
    evidence: tuple[Scored[Evidence], ...]


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    queries: tuple[str, ...]
    sections: tuple[RetrievedSection, ...]
    evidence_scores: dict[str, float]
    confidence: float
    concept_overlap: frozenset[str]
    answerable: bool

    @property
    def top(self) -> RetrievedSection | None:
        return self.sections[0] if self.sections else None


class Retriever:
    """Retrieve citable sections with a lexical vector model and query decomposition."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.section_index = SparseVectorIndex(
            list(corpus.sections), key=lambda section: section.uid, text=lambda section: section.search_text
        )
        self.evidence_index = SparseVectorIndex(
            list(corpus.evidence), key=lambda evidence: evidence.uid, text=lambda evidence: evidence.search_text
        )

    @staticmethod
    def _numeric_context(question: str) -> str:
        return " ".join(re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", question))

    @classmethod
    def decompose(cls, question: str) -> list[tuple[str, float]]:
        """Produce full-query and clause-level probes for multi-part questions."""
        parts = [part.strip() for part in CLAUSE_SPLIT_RE.split(question) if part.strip()]
        queries: list[tuple[str, float]] = [(question, 1.0)]
        if len(parts) > 1:
            numbers = cls._numeric_context(question)
            for part in parts:
                probe = f"{numbers} {part}".strip()
                queries.append((probe, 0.92))
            # A later clause can contain pronouns such as "them"; add a compact
            # lexical context from the preceding clause as a lower-weight probe.
            for index in range(1, len(parts)):
                context = " ".join(content_words(parts[index - 1])[:10])
                probe = f"{context} {parts[index]}".strip()
                queries.append((probe, 0.70))

        unique: list[tuple[str, float]] = []
        seen: set[str] = set()
        normalized = normalize_text(question)
        for query, weight in sorted(queries, key=lambda pair: pair[1], reverse=True):
            key = normalize_text(query)
            if key in seen:
                continue
            seen.add(key)
            unique.append((query, 1.0 if key == normalized else weight))
        return unique

    def retrieve(self, question: str) -> RetrievalResult:
        probes = self.decompose(question)
        section_scores: dict[str, float] = {}
        evidence_scores: dict[str, float] = {}
        for query, weight in probes:
            for result in self.section_index.search(query, top_k=10):
                value = result.score * weight
                section_scores[result.item.uid] = max(section_scores.get(result.item.uid, 0.0), value)
            for result in self.evidence_index.search(query, top_k=18):
                value = result.score * weight
                evidence_scores[result.item.uid] = max(evidence_scores.get(result.item.uid, 0.0), value)

        question_concepts = concept_names(question)
        question_numbers = {
            value
            for value in re.findall(r"\b\d{4,}\b", normalize_text(question))
            if not value.startswith("202")
        }
        retrieved: list[RetrievedSection] = []
        for section in self.corpus.sections:
            scored_evidence = [
                Scored(item=evidence, score=evidence_scores.get(evidence.uid, 0.0))
                for evidence in section.evidence
            ]
            scored_evidence.sort(key=lambda result: result.score, reverse=True)
            top_evidence = scored_evidence[:2]
            best_ev = top_evidence[0].score if top_evidence else 0.0
            second_ev = top_evidence[1].score if len(top_evidence) > 1 else 0.0
            base_section = section_scores.get(section.uid, 0.0)
            concept_overlap = question_concepts & section.concepts
            concept_bonus = 0.018 * min(len(concept_overlap), 4)
            numeric_bonus = 0.0
            if question_numbers:
                section_numbers = set(re.findall(r"\b\d{4,}\b", normalize_text(section.search_text)))
                if question_numbers & section_numbers:
                    numeric_bonus = 0.025
            combined = (
                0.78 * base_section
                + 0.36 * best_ev
                + 0.10 * second_ev
                + concept_bonus
                + numeric_bonus
            )
            retrieved.append(
                RetrievedSection(
                    section=section,
                    score=combined,
                    evidence=tuple(scored_evidence),
                )
            )

        retrieved.sort(key=lambda result: result.score, reverse=True)
        top_sections = retrieved[:6]
        best_section_score = top_sections[0].score if top_sections else 0.0
        best_evidence_score = max(evidence_scores.values(), default=0.0)
        confidence = 0.62 * best_section_score + 0.38 * best_evidence_score
        overlap = frozenset(
            concept
            for section in top_sections[:3]
            for concept in (question_concepts & section.section.concepts)
        )

        # Conservative refusal: an explicit unsupported topic must have a
        # matching concept in a retrieved section, and general questions need
        # both a minimum score and at least one shared policy concept.
        unsupported = question_concepts & UNSUPPORTED_TOPIC_CONCEPTS
        has_support_for_unsupported = bool(unsupported & overlap)
        answerable = (
            bool(top_sections)
            and not (unsupported and not has_support_for_unsupported)
            and confidence >= 0.105
            and best_section_score >= 0.075
            and (bool(overlap) or confidence >= 0.22)
        )

        return RetrievalResult(
            question=question,
            queries=tuple(query for query, _ in probes),
            sections=tuple(top_sections),
            evidence_scores=evidence_scores,
            confidence=confidence,
            concept_overlap=overlap,
            answerable=answerable,
        )

    def evidence_similarity(self, query: str, evidence: Evidence) -> float:
        return self.evidence_index.similarity(query, evidence.uid)

    def rank_evidence(self, query: str, evidence: Iterable[Evidence]) -> list[Scored[Evidence]]:
        ranked = [
            Scored(item=item, score=self.evidence_similarity(query, item))
            for item in evidence
        ]
        ranked.sort(key=lambda result: result.score, reverse=True)
        return ranked
