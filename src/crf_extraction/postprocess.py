"""Turn raw model predictions into final ones: abstention first, then validation."""

from __future__ import annotations

from pydantic import BaseModel, Field

from crf_extraction.retrieval.knowledge import ItemKnowledge
from crf_extraction.schema import CRFItem, ItemPrediction
from crf_extraction.uncertainty import abstain
from crf_extraction.validation import validate


class PostprocessConfig(BaseModel):
    threshold: float | None = Field(default=None, ge=0, le=1)  # None = plain argmax
    validate_predictions: bool = True


def finalize(
    prediction: ItemPrediction,
    item: CRFItem,
    knowledge: ItemKnowledge,
    note: str,
    config: PostprocessConfig,
) -> ItemPrediction:
    if config.threshold is not None:
        prediction = abstain(prediction, config.threshold)
    if config.validate_predictions:
        prediction = validate(prediction, item, knowledge, note)
    return prediction
