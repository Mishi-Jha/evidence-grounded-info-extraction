# Architecture and decisions

```
note ─► segment_note ─► EvidenceRetriever ─► EvidenceGroundedExtractor ─► abstain ─► validate ─► evaluate / submit
        exact offsets    FAISS + cues         Qwen3 option scoring         threshold   rules
                              │
                              └─ no evidence ─► "unknown", no LLM call
```

| Stage | Module | Decision | Why |
|---|---|---|---|
| Preprocessing | `preprocessing.py` | Never rewrite the note; segments carry character offsets. | Evidence can be checked with `note[start:end] == quote`. |
| Retrieval | `retrieval/` | Dense multilingual embeddings (exact FAISS index per note) combined with English/Italian cue words. | Notes are full of abbreviations that embeddings miss; cues miss paraphrases. |
| Retrieval gate | `retriever.py` | An item without evidence stays `unknown`. | About 95% of items are unknown, so this removes most LLM calls. |
| Extraction | `extraction/evidence_grounded.py` | The model fills `{"evidence": i, "value": v}` by scoring closed option sets. | Output always parses, values are always valid, evidence is a pointer and cannot be invented, and every item gets a probability. |
| Uncertainty | `uncertainty.py` | `P(value) = P(some evidence) × P(value \| best evidence)`; one global threshold. | One parameter is all that 80 development notes can support. |
| Validation | `validation.py` | Grounding check, lab items need a reported result, vital signs are categorised from their numbers. | Deterministic checks are cheap, and each change is recorded as a flag. |
| Evaluation | `evaluation/metrics.py` | Re-implements the organisers' `scoring.py`; a test checks parity. | Published numbers are only comparable under the same metric. |

Raw model output is stored once. Abstention and validation run afterwards, so ablations and
threshold tuning need no new LLM calls.

## Facts about the task that are easy to miss

* **The metric is averaged per note.** The paper says "macro-F1"; the organisers' script computes
  it over the labels present in one note and then averages over notes. A note with no known items
  scores 1.0 if everything is predicted `unknown`.
* **The floor is high.** Because of this, predicting only `unknown` scores 41.9 on English
  development. Always read scores against the two no-LLM controls that `crf evaluate` prints.
* **Lab labels differ between paper and data.** The option list says `measured`; the released gold
  stores the literal text, such as `97%`. `--view normalized` (default) uses the paper's
  definition; `--view literal` reproduces the script run on the released files. Which of the two
  the leaderboard used is not documented.

## Choices the paper leaves open

* Few-shot examples of the baseline: one known-value example if train has one, then `unknown`.
* Vital-sign cut-offs: standard adult ranges. The blood-pressure limit is strict (above 140/90)
  because clinicians labelled 140/85 and 130/90 as normotensive in train.

## Avoiding data leakage

* Cue words, prompts, the dense cut-off and the ranges use general knowledge and the 10 train notes.
* On development, the abstention threshold is cross-fitted: each note uses a threshold tuned on
  other notes. For test, tune on development (`crf tune`) and pass `--threshold`.
* Disclosure: while exploring the data, the author read three development notes and the list of
  distinct development and test labels. Cue words traceable to them were removed.
