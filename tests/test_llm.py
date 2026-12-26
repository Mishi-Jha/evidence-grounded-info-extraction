import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from crf_extraction.llm.base import ScriptedBackend
from crf_extraction.llm.hf import HFBackend, LLMConfig, model_kwargs


class CharTokenizer:
    """One token per character: enough to test the scoring maths without a download."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 126 + 2 for c in text]}

    def apply_chat_template(self, messages, **_):
        return "".join(m["content"] for m in messages) + ">"

    def decode(self, ids, **_):
        return " ".join(map(str, ids))


@pytest.fixture()
def backend():
    torch.manual_seed(0)
    b = object.__new__(HFBackend)
    config = Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        eos_token_id=1, pad_token_id=0, bos_token_id=None,
    )
    b.device, b.tokenizer = "cpu", CharTokenizer()
    b.model = Qwen3ForCausalLM(config).eval()
    b._ids, b._cache = [], None
    from transformers import DynamicCache

    b._cache = DynamicCache()
    return b


def brute_force(b, text, options, suffix):
    ids = b.tokenizer(text)["input_ids"]
    scores = []
    for o in options:
        full = ids + b.tokenizer(o + suffix)["input_ids"]
        with torch.inference_mode():
            lp = torch.log_softmax(b.model(torch.tensor([full])).logits[0].float(), -1)
        scores.append(sum(lp[i - 1, full[i]] for i in range(len(ids), len(full))))
    return torch.softmax(torch.stack(scores), 0).tolist()


def test_choose_matches_uncached_scoring(backend):
    options = ["y", "unknown", "certainly not"]
    # Repeated and diverging prompts exercise cache reuse, cropping and reset.
    for content in ["note one", "note one", "note two is longer", "note", "zzz"]:
        got = backend.choose([{"role": "user", "content": content}], '{"v": "', options, '"')
        want = brute_force(backend, content + '>{"v": "', options, '"')
        assert list(got.values()) == pytest.approx(want, abs=1e-4)
        assert sum(got.values()) == pytest.approx(1)


def test_choose_single_token_options(backend):
    got = backend.choose([{"role": "user", "content": "q"}], "", ["1", "2"], "")
    assert list(got.values()) == pytest.approx(brute_force(backend, "q>", ["1", "2"], ""), abs=1e-4)


def test_generate_matches_uncached_greedy(backend):
    text = backend.generate([{"role": "user", "content": "hello"}], max_new_tokens=6)
    ids = backend.tokenizer("hello>")["input_ids"]
    new = []
    with torch.inference_mode():
        while len(new) < 6:
            t = int(backend.model(torch.tensor([ids + new])).logits[0, -1].argmax())
            if t == 1:
                break
            new.append(t)
    assert text == " ".join(map(str, new))


def test_precision_per_device(monkeypatch):
    assert model_kwargs(LLMConfig(), "cpu") == {"dtype": "float32"}
    assert model_kwargs(LLMConfig(), "cuda") == {"dtype": "auto"}
    four_bit = LLMConfig(load_in_4bit=True)
    with pytest.raises(ValueError, match="CUDA"):
        model_kwargs(four_bit, "cpu")
    for native, dtype in ((True, torch.bfloat16), (False, torch.float16)):
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation, n=native: n)
        got = model_kwargs(four_bit, "cuda")
        assert got["dtype"] == got["quantization_config"].bnb_4bit_compute_dtype == dtype
        assert got["quantization_config"].load_in_4bit and got["device_map"] == {"": "cuda"}


def test_scripted_backend_normalises():
    b = ScriptedBackend(choose=lambda m, p, o: {"y": 3, "n": 1})
    assert b.choose([], "", ["y", "n", "unknown"], '"') == {"y": 0.75, "n": 0.25, "unknown": 0}


@pytest.mark.model
def test_real_qwen3_answers_from_evidence():
    b = HFBackend(LLMConfig(model_name="Qwen/Qwen3-0.6B"))
    q = "Evidence: '{}'. Does the patient have chest pain? Reply y or n."
    ask = lambda e: b.choose([{"role": "user", "content": q.format(e)}], "", ["y", "n"], "")  # noqa: E731
    assert ask("severe chest pain")["y"] > ask("no chest pain")["y"]
