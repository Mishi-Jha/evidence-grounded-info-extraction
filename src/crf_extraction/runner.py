"""Run an experiment with resume, and post-process / score finished runs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from crf_extraction.config import ExperimentConfig
from crf_extraction.evaluation.metrics import (
    Comparison, LabelView, Report, aligned_labels, evaluate, note_macro_f1, paired_bootstrap,
)
from crf_extraction.extraction.base import Extractor
from crf_extraction.postprocess import PostprocessConfig, finalize
from crf_extraction.retrieval.knowledge import knowledge_for, load_knowledge
from crf_extraction.schema import ClinicalNote, CRFItem, ItemPrediction, NotePrediction
from crf_extraction.uncertainty import cross_fitted_thresholds, tune_threshold

THRESHOLD_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))


def build_extractor(
    config: ExperimentConfig, items: list[CRFItem], train: list[ClinicalNote]
) -> Extractor:
    from crf_extraction.extraction.baseline import AllUnknownExtractor, BaselineExtractor

    if config.approach == "all_unknown":
        return AllUnknownExtractor(items)

    from crf_extraction.llm.hf import HFBackend

    if config.approach == "baseline":
        return BaselineExtractor(
            items, train, HFBackend(config.llm), **config.baseline.model_dump()
        )

    from crf_extraction.extraction.evidence_grounded import EvidenceGroundedExtractor
    from crf_extraction.retrieval.embedder import SentenceTransformerEmbedder
    from crf_extraction.retrieval.retriever import EvidenceRetriever

    embedder = SentenceTransformerEmbedder(config.retrieval.embedding_model, config.llm.device)
    retriever = EvidenceRetriever(items, embedder, config.retrieval)
    return EvidenceGroundedExtractor(retriever, HFBackend(config.llm))


class RunStore:
    """Append-only predictions of one run: ``<root>/<name>/<split>_<lang>/``."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / "predictions.jsonl"

    def check_config(self, config: ExperimentConfig) -> None:
        """Refuse to resume a run whose settings changed: results would be mixed."""
        self.directory.mkdir(parents=True, exist_ok=True)
        saved, current = self.directory / "config.json", config.model_dump_json(indent=2)
        # Compare parsed settings, so options added later (with defaults) do not block a resume.
        if saved.exists() and ExperimentConfig(**json.loads(saved.read_text("utf-8"))) != config:
            raise ValueError(f"{self.directory} holds a run with other settings; rename the config")
        saved.write_text(current, encoding="utf-8")

    def load(self) -> dict[tuple[str, str], ItemPrediction]:
        rows = {}
        if self.path.exists():
            lines = self.path.read_text(encoding="utf-8").split("\n")
            for number, line in enumerate(lines):
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if number != len(lines) - 1:
                        raise
                    # Interrupted while writing: drop the partial last line.
                    kept = "\n".join(lines[:-1])
                    self.path.write_text(kept + "\n" if kept else "", encoding="utf-8", newline="\n")
                    continue
                p = ItemPrediction(**row["prediction"])
                rows[row["document_id"], p.item] = p
        return rows

    def run(self, extractor: Extractor, notes: list[ClinicalNote], progress=lambda n: None) -> int:
        done = self.load()
        written = 0
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            for document_id, p in extractor.extract(notes, done.keys()):
                row = {"document_id": document_id, "prediction": p.model_dump(exclude_defaults=True)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                progress(written)
        return written

    def predictions(self, notes: list[ClinicalNote], items: list[CRFItem]) -> list[NotePrediction]:
        rows = self.load()
        missing = sum((n.document_id, i.name) not in rows for n in notes for i in items)
        if missing:
            raise ValueError(f"run is incomplete: {missing} predictions missing in {self.path}")
        return [
            NotePrediction(
                document_id=n.document_id,
                predictions=[rows[n.document_id, i.name] for i in items],
            )
            for n in notes
        ]


class Scorer:
    """Scores one finished run under different post-processing settings."""

    def __init__(
        self,
        notes: list[ClinicalNote],
        raw: list[NotePrediction],
        items: list[CRFItem],
        view: LabelView = "normalized",
    ):
        self.notes, self.raw, self.items, self.view = notes, raw, items, view
        table = load_knowledge()
        self.knowledge = {i.name: knowledge_for(i, table) for i in items}
        self._note_scores = lru_cache(maxsize=None)(self._note_scores_uncached)

    def _finalize(self, index: int, config: PostprocessConfig) -> NotePrediction:
        note, raw = self.notes[index], self.raw[index]
        by_name = {p.item: p for p in raw.predictions}
        return NotePrediction(
            document_id=raw.document_id,
            predictions=[
                finalize(by_name[i.name], i, self.knowledge[i.name], note.clinical_note, config)
                for i in self.items
            ],
        )

    def final(self, config: PostprocessConfig, thresholds: Sequence[float] | None = None):
        """Final predictions; ``thresholds`` optionally sets one threshold per note."""
        configs = [config] * len(self.notes)
        if thresholds is not None:
            configs = [config.model_copy(update={"threshold": float(t)}) for t in thresholds]
        return [self._finalize(i, c) for i, c in enumerate(configs)]

    def report(self, config: PostprocessConfig, thresholds=None) -> Report:
        return evaluate(self.notes, self.final(config, thresholds), self.items, self.view)

    def _note_scores_uncached(self, threshold: float, validated: bool) -> list[float]:
        config = PostprocessConfig(threshold=threshold, validate_predictions=validated)
        return [
            note_macro_f1(*aligned_labels(n, p, self.items, self.view))
            for n, p in zip(self.notes, self.final(config))
        ]

    def _mean_score(self, validated: bool):
        def score(threshold: float, note_ids: Sequence[int]) -> float:
            scores = self._note_scores(threshold, validated)
            return sum(scores[i] for i in note_ids) / len(note_ids)

        return score

    def tune(self, validated: bool = True) -> float:
        return tune_threshold(self._mean_score(validated), range(len(self.notes)), THRESHOLD_GRID)

    def cross_fitted(self, validated: bool = True):
        return cross_fitted_thresholds(self._mean_score(validated), len(self.notes), THRESHOLD_GRID)

    def _control(self, config: PostprocessConfig) -> Report:
        """Same post-processing applied to empty predictions: what works without a model."""
        blank = [
            NotePrediction(
                document_id=n.document_id,
                predictions=[ItemPrediction(item=i.name) for i in self.items],
            )
            for n in self.notes
        ]
        return Scorer(self.notes, blank, self.items, self.view).report(config)

    def ablation(self) -> dict[str, Report]:
        """Effect of each post-processing stage, with cross-fitted (unbiased) thresholds."""
        off = PostprocessConfig(validate_predictions=False)
        rows = {"control: all unknown": self._control(off)}
        rows["control: vital rules, no LLM"] = self._control(PostprocessConfig())
        rows["raw model output"] = self.report(off)
        if not any(p.probabilities for n in self.raw for p in n.predictions):
            # Baseline: no probabilities or evidence, so only the vital-sign rules can apply.
            rows["+ vital rules"] = self.report(PostprocessConfig(vital_rules_only=True))
            return rows
        rows["+ validation"] = self.report(PostprocessConfig())
        if len(self.notes) >= 2:
            rows["+ abstention"] = self.report(off, self.cross_fitted(validated=False))
            rows["+ abstention + validation"] = self.report(PostprocessConfig(), self.cross_fitted())
        return rows


def compare(proposed: dict[str, Report], baseline: dict[str, Report]) -> dict[str, Comparison]:
    """Paired comparisons at matching stages, given two results of :meth:`Scorer.ablation`."""
    full = proposed["+ abstention + validation"]
    pairs = {
        "raw vs raw": (proposed["raw model output"], baseline["raw model output"]),
        "full vs baseline + vital rules": (full, baseline["+ vital rules"]),
        "full vs vital rules, no LLM": (full, proposed["control: vital rules, no LLM"]),
    }
    return {name: paired_bootstrap(a.note_scores, b.note_scores) for name, (a, b) in pairs.items()}
