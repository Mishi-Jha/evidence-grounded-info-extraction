"""Backend interface shared by the baseline and the proposed extractor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

Message = dict[str, str]  # {"role": ..., "content": ...}


class LLMBackend(Protocol):
    def generate(self, messages: list[Message], max_new_tokens: int) -> str:
        """Greedy completion (baseline)."""
        ...

    def choose(
        self, messages: list[Message], prefix: str, options: Sequence[str], suffix: str
    ) -> dict[str, float]:
        """P(option | messages, prefix), normalised over ``options`` (proposed system).

        ``prefix`` is the start of the assistant reply. ``suffix`` closes the option (such
        as a JSON quote) and is scored with it, so "A" is not favoured just for being a
        prefix of a longer answer.
        """
        ...


class ScriptedBackend:
    """Deterministic backend for tests: delegates to plain functions and logs calls."""

    def __init__(
        self,
        generate: Callable[[list[Message]], str] | None = None,
        choose: Callable[[list[Message], str, Sequence[str]], dict[str, float]] | None = None,
    ):
        self._generate, self._choose = generate, choose
        self.calls: list[tuple[str, list[Message]]] = []

    def generate(self, messages, max_new_tokens):
        self.calls.append(("generate", messages))
        return self._generate(messages)

    def choose(self, messages, prefix, options, suffix):
        self.calls.append(("choose", messages))
        weights = self._choose(messages, prefix, options)
        total = sum(weights.get(o, 0.0) for o in options)
        return {o: weights.get(o, 0.0) / total for o in options}
