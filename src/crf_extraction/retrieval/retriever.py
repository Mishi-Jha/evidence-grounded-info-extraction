"""Hybrid evidence retrieval: FAISS dense search fused with lexical cues.

Why hybrid: ED notes are dense with abbreviations ("Sat 95%", "PCR n.n.") that sentence
embeddings represent poorly, while cues miss paraphrases. An item with neither a cue hit
nor a sufficiently similar segment has no evidence, so it stays ``unknown`` without an LLM
call. This matters because about 95% of all items are unknown.
"""

from __future__ import annotations

import faiss
import numpy as np
from pydantic import BaseModel, Field

from crf_extraction.preprocessing import normalize_for_search, segment_note
from crf_extraction.retrieval.embedder import Embedder
from crf_extraction.retrieval.knowledge import ItemKnowledge, knowledge_for, load_knowledge
from crf_extraction.schema import CRFItem, Evidence, Segment


class RetrievalConfig(BaseModel):
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    top_k: int = Field(default=3, ge=1)
    cue_weight: float = Field(default=1.0, ge=0)
    # Cosine needed to accept a segment that contains no cue. Chosen on the train split.
    min_dense: float = 0.5


class EvidenceRetriever:
    def __init__(
        self,
        items: list[CRFItem],
        embedder: Embedder,
        config: RetrievalConfig | None = None,
        knowledge: dict[str, ItemKnowledge] | None = None,
    ):
        self.config = config or RetrievalConfig()
        self.embedder = embedder
        table = load_knowledge() if knowledge is None else knowledge
        self.items = items
        self.knowledge = [knowledge_for(i, table) for i in items]
        self.queries = embedder.encode([k.description for k in self.knowledge])

    def retrieve(self, note: str) -> dict[str, list[Evidence]]:
        """Best segments per item, highest score first; empty list = no evidence."""
        segments = segment_note(note)
        if not segments:
            return {item.name: [] for item in self.items}
        dense = self._dense_scores(segments)
        texts = [normalize_for_search(s.text) for s in segments]
        result = {}
        for row, item in enumerate(self.items):
            pattern = self.knowledge[row].pattern
            cues = np.array([bool(pattern and pattern.search(t)) for t in texts])
            fused = dense[row] + self.config.cue_weight * cues
            accepted = cues | (dense[row] >= self.config.min_dense)
            order = [i for i in np.argsort(-fused, kind="stable") if accepted[i]]
            result[item.name] = [
                Evidence(segment=segments[i], score=float(fused[i]))
                for i in order[: self.config.top_k]
            ]
        return result

    def _dense_scores(self, segments: list[Segment]) -> np.ndarray:
        """Cosine of every (item, segment) pair, via an exact FAISS index on this note."""
        vectors = self.embedder.encode([s.text for s in segments])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        scores, ids = index.search(self.queries, len(segments))
        dense = np.empty_like(scores)
        np.put_along_axis(dense, ids, scores, axis=1)
        return dense
