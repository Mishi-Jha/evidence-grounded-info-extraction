"""Hugging Face causal-LM backend (Qwen3 by default, thinking disabled as in the paper)."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from crf_extraction.llm.base import Message


class LLMConfig(BaseModel):
    model_name: str = "Qwen/Qwen3-8B"
    revision: str | None = None
    # "auto" = the checkpoint's dtype on GPU, but float32 on CPU: laptop CPUs without native
    # bfloat16 were measured to be about three times slower with it.
    dtype: str = "auto"
    device: str | None = None  # None = CUDA when available
    cpu_threads: int | None = None
    # 4-bit NF4 weights (CUDA only, needs the "gpu4bit" extra): fits Qwen3-8B on a 16 GB GPU.
    load_in_4bit: bool = False


def model_kwargs(config: LLMConfig, device: str) -> dict:
    """Arguments for ``from_pretrained`` that depend on precision and device."""
    if config.load_in_4bit:
        if not device.startswith("cuda"):
            raise ValueError("load_in_4bit needs a CUDA GPU")
        # The T4 only emulates bfloat16, which is slow; use float16 there.
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        compute = torch.bfloat16 if native_bf16 else torch.float16
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute
        )
        return {
            "dtype": compute,
            "quantization_config": quantization,
            "device_map": {"": device},
        }
    dtype = "float32" if config.dtype == "auto" and device == "cpu" else config.dtype
    return {"dtype": dtype}


class HFBackend:
    """Greedy generation and constrained option scoring with prefix caching.

    Consecutive prompts usually share a long prefix (system prompt, few-shot turns). The
    KV cache of the last prompt is cropped to the common prefix instead of recomputed.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if config.cpu_threads and self.device == "cpu":
            torch.set_num_threads(config.cpu_threads)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, revision=config.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name, revision=config.revision, **model_kwargs(config, self.device)
        )
        if not config.load_in_4bit:  # quantised weights are already placed by device_map
            self.model.to(self.device)
        self.model.eval()
        self._ids: list[int] = []
        self._cache = DynamicCache()

    def _prompt_ids(self, messages: list[Message], prefix: str = "") -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tokenizer(text + prefix, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def _last_logits(self, ids: list[int]) -> torch.Tensor:
        """Logits after ``ids``; leaves the cache holding exactly ``ids``."""
        shared = 0
        for a, b in zip(self._ids, ids):
            if a != b:
                break
            shared += 1
        shared = min(shared, len(ids) - 1)  # always feed at least one token
        if shared < len(self._ids):
            if shared:
                self._cache.crop(shared - len(self._ids))
            else:
                self._cache = DynamicCache()
        self._ids = []  # stays empty if the forward pass fails half-way
        out = self.model(
            input_ids=torch.tensor([ids[shared:]], device=self.device),
            past_key_values=self._cache,
            use_cache=True,
            logits_to_keep=1,
        )
        self._cache, self._ids = out.past_key_values, list(ids)
        return out.logits[0, -1]

    def generate(self, messages: list[Message], max_new_tokens: int) -> str:
        ids = self._prompt_ids(messages)
        stop = set(self._eos_ids())
        new: list[int] = []
        while len(new) < max_new_tokens:
            token = int(self._last_logits(ids + new).argmax())
            if token in stop:
                break
            new.append(token)
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()

    def _eos_ids(self) -> list[int]:
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        return eos if isinstance(eos, list) else [eos]

    @torch.inference_mode()
    def choose(
        self, messages: list[Message], prefix: str, options: Sequence[str], suffix: str
    ) -> dict[str, float]:
        first = torch.log_softmax(self._last_logits(self._prompt_ids(messages, prefix)).float(), -1)
        encoded = [self.tokenizer(o + suffix, add_special_tokens=False)["input_ids"] for o in options]
        totals = first[torch.tensor([e[0] for e in encoded], device=self.device)]
        longest = max(map(len, encoded))
        if longest > 1:
            # One batched pass over all options, continuing from a copy of the prompt cache.
            # Right padding is safe: causal attention never looks ahead to it.
            pad = self.tokenizer.pad_token_id or 0
            batch = torch.tensor(
                [e + [pad] * (longest - len(e)) for e in encoded], device=self.device
            )
            cache = copy.deepcopy(self._cache)
            cache.batch_repeat_interleave(len(encoded))
            logits = self.model(
                input_ids=batch[:, :-1], past_key_values=cache, use_cache=True
            ).logits
            step = torch.log_softmax(logits.float(), -1)
            gold = step.gather(2, batch[:, 1:].unsqueeze(-1)).squeeze(-1)
            lengths = torch.tensor([len(e) for e in encoded], device=self.device)
            mask = torch.arange(1, longest, device=self.device)[None] < lengths[:, None]
            totals = totals + (gold * mask).sum(1)
        return dict(zip(options, torch.softmax(totals, 0).tolist()))
