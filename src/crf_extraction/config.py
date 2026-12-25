"""Experiment configuration, loaded from ``configs/*.yaml``. Unknown keys are errors."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from crf_extraction.llm.hf import LLMConfig
from crf_extraction.retrieval.retriever import RetrievalConfig


class BaselineConfig(BaseModel):
    shots: int = Field(default=2, ge=0)
    max_new_tokens: int = Field(default=16, ge=1)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[\w.\-]+$")  # also the output folder name
    approach: Literal["all_unknown", "baseline", "evidence_grounded"]
    llm: LLMConfig = LLMConfig()
    baseline: BaselineConfig = BaselineConfig()
    retrieval: RetrievalConfig = RetrievalConfig()

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
