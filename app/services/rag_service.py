"""
Retrieval-Augmented Generation over a user's roadmap.

Design decisions (see README for full justification):

1. Chunking: the roadmap is decomposed into small, semantically coherent
   chunks — one per skill, one per task (including its subtasks), plus a
   single summary chunk. This keeps each chunk focused enough that
   retrieval returns precise, relevant context instead of the whole
   roadmap dumped into the prompt.

2. Embeddings: TF-IDF vectors (scikit-learn) rather than a hosted
   embedding API. Roadmaps are short documents (dozens of chunks, not
   millions), so a lexical vector space is fast, free, fully local/
   deterministic, and avoids adding a second network dependency
   (Grok is not guaranteed to expose an embeddings endpoint). This is a
   legitimate, explainable retrieval strategy for a corpus of this size;
   for a production system with a much larger knowledge base, this is the
   component that would be swapped for a dense embedding model + a real
   vector DB (e.g. pgvector/FAISS with a sentence-transformer model).

3. Vector storage: an in-memory per-roadmap index (fit fresh per roadmap,
   since each roadmap is its own isolated knowledge base — there's no
   value in a shared global index here).

4. Retrieval strategy: cosine similarity over the TF-IDF matrix, top-K
   (configurable, default 4), with a minimum similarity floor so
   irrelevant chunks aren't forced into the prompt when the user asks
   something the roadmap doesn't cover.
"""
import logging
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import get_settings
from app.models.schemas import RetrievedChunk, RoadmapResponse

logger = logging.getLogger(__name__)

MIN_SIMILARITY = 0.05


@dataclass
class _Chunk:
    chunk_id: str
    text: str


def build_chunks(roadmap: RoadmapResponse) -> list[_Chunk]:
    chunks: list[_Chunk] = [
        _Chunk(
            chunk_id="summary",
            text=(
                f"Goal: {roadmap.goal_title}. Total estimated hours: "
                f"{roadmap.estimated_hours}. Core skills covered: "
                f"{', '.join(roadmap.skills)}."
            ),
        ),
        _Chunk(
            chunk_id="skills",
            text=f"Skills in this roadmap: {', '.join(roadmap.skills)}.",
        ),
    ]
    for i, task in enumerate(roadmap.tasks):
        subtasks = ", ".join(s.title for s in task.subtasks) or "no subtasks listed"
        chunks.append(
            _Chunk(
                chunk_id=f"task-{i}",
                text=(
                    f"Task: {task.title}. Estimated hours: {task.estimated_hours}. "
                    f"Subtasks: {subtasks}."
                ),
            )
        )
    return chunks


class RoadmapRAGIndex:
    """A retrieval index scoped to a single roadmap."""

    def __init__(self, roadmap: RoadmapResponse) -> None:
        self._chunks = build_chunks(roadmap)
        self._vectorizer = TfidfVectorizer(stop_words="english")
        corpus = [c.text for c in self._chunks]
        self._matrix = self._vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix)[0]
        ranked_idx = np.argsort(scores)[::-1][:top_k]

        results: list[RetrievedChunk] = []
        for idx in ranked_idx:
            score = float(scores[idx])
            if score < MIN_SIMILARITY:
                continue
            chunk = self._chunks[idx]
            results.append(RetrievedChunk(chunk_id=chunk.chunk_id, text=chunk.text, score=round(score, 4)))
        return results


# Per-roadmap index cache — rebuilding a TF-IDF index for a handful of
# chunks is cheap, but caching avoids redundant work across chat turns.
_index_cache: dict[str, RoadmapRAGIndex] = {}


def get_index(roadmap: RoadmapResponse) -> RoadmapRAGIndex:
    if roadmap.roadmap_id not in _index_cache:
        _index_cache[roadmap.roadmap_id] = RoadmapRAGIndex(roadmap)
    return _index_cache[roadmap.roadmap_id]


def retrieve_context(roadmap: RoadmapResponse, query: str) -> list[RetrievedChunk]:
    top_k = get_settings().rag_top_k
    index = get_index(roadmap)
    results = index.retrieve(query, top_k=top_k)
    if not results:
        # Fall back to the summary chunk so the LLM still has basic
        # grounding even when nothing scores above the similarity floor.
        summary = next(c for c in build_chunks(roadmap) if c.chunk_id == "summary")
        results = [RetrievedChunk(chunk_id=summary.chunk_id, text=summary.text, score=0.0)]
    logger.info("Retrieved %d chunks for query %r", len(results), query[:60])
    return results
