"""A tiny in-memory TF-IDF vector store backed by the Python standard library."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Generic, Hashable, TypeVar

from .textutils import features

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)


@dataclass(frozen=True)
class Scored(Generic[T]):
    item: T
    score: float


class SparseVectorIndex(Generic[T, K]):
    def __init__(self, items: list[T], *, key: Callable[[T], K], text: Callable[[T], str]):
        self.items = list(items)
        self.keys = [key(item) for item in self.items]
        self._positions = {item_key: index for index, item_key in enumerate(self.keys)}

        raw_vectors = [features(text(item)) for item in self.items]
        document_frequency: Counter[str] = Counter()
        for vector in raw_vectors:
            document_frequency.update(vector.keys())
        total = max(1, len(raw_vectors))
        self.idf = {
            feature: math.log((total + 1) / (count + 1)) + 1.0
            for feature, count in document_frequency.items()
        }
        self.vectors = [self._weight_vector(vector) for vector in raw_vectors]
        self.norms = [math.sqrt(sum(value * value for value in vector.values())) for vector in self.vectors]

    def _weight_vector(self, vector: Counter[str]) -> dict[str, float]:
        # Unknown query/chunk features are ignored; known features are IDF weighted.
        return {
            feature: value * self.idf.get(feature, 0.0)
            for feature, value in vector.items()
            if feature in self.idf
        }

    def query_vector(self, text: str) -> dict[str, float]:
        return self._weight_vector(features(text))

    @staticmethod
    def _dot(left: dict[str, float], right: dict[str, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(feature, 0.0) for feature, value in left.items())

    @staticmethod
    def _norm(vector: dict[str, float]) -> float:
        return math.sqrt(sum(value * value for value in vector.values()))

    def similarity_vector(self, query: str, vector: dict[str, float], norm: float) -> float:
        query_vector = self.query_vector(query)
        query_norm = self._norm(query_vector)
        if not query_norm or not norm:
            return 0.0
        return self._dot(query_vector, vector) / (query_norm * norm)

    def similarity(self, query: str, key: K) -> float:
        position = self._positions.get(key)
        if position is None:
            return 0.0
        return self.similarity_vector(query, self.vectors[position], self.norms[position])

    def search(self, query: str, top_k: int = 8) -> list[Scored[T]]:
        query_vector = self.query_vector(query)
        query_norm = self._norm(query_vector)
        if not query_norm:
            return []
        scored: list[Scored[T]] = []
        for item, vector, norm in zip(self.items, self.vectors, self.norms):
            score = self._dot(query_vector, vector) / (query_norm * norm) if norm else 0.0
            scored.append(Scored(item=item, score=score))
        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:top_k]
