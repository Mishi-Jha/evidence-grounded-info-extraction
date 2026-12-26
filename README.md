# Evidence-Grounded Clinical Information Extraction

Fills a clinical Case Report Form (CRF) from emergency-department notes, and shows the exact
sentence behind every value it fills in.

Built for the [CRF 2026 shared task](https://sites.google.com/fbk.eu/crf/) (CL4Health @ LREC 2026):
134 items per note, in English and Italian, where about 95% of the items must be answered `unknown`.

## Approaches

| | Baseline (from the paper) | Proposed |
|---|---|---|
| Input to the model | Full note + 2 examples | Only retrieved evidence segments |
| LLM prompts per note | 134 | about 24–30 (measured on train) |
| Output | Free text, parsed | JSON fields chosen from closed option sets |
| Evidence | None | Exact character span in the note |
| Uncertainty | None | Probability per option, tunable abstention |
| Validation | Valid-option check | Grounding, lab-result and vital-sign range checks |

Design reasons and task pitfalls: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
crf download                  # official data from Hugging Face into data/ (git-ignored)
pytest -m "not model"         # fast tests; plain `pytest` also loads Qwen3-0.6B
```

## Run an experiment

```bash
crf run      --config configs/proposed_qwen3_0.6b.yaml --split development --lang en --limit 10
crf evaluate --config configs/proposed_qwen3_0.6b.yaml --split development --lang en --limit 10
```

`run` can be interrupted and continues where it stopped. `evaluate` prints the official metric
after each stage, next to two controls that use no LLM.

To compare a finished proposed run with a finished baseline run on the same notes:

```bash
crf compare --config configs/proposed_qwen3_8b_4bit.yaml --baseline configs/baseline_qwen3_8b_4bit.yaml
```

| Config | Hardware |
|---|---|
| `baseline_qwen3_8b`, `proposed_qwen3_8b` | GPU with about 18 GB of memory; the paper's model |
| `baseline_qwen3_8b_4bit`, `proposed_qwen3_8b_4bit` | 16 GB CUDA GPU, such as the free Colab T4; needs `pip install -e ".[gpu4bit]"` |
| `proposed_qwen3_1.7b` | CPU, slow |
| `baseline_qwen3_0.6b`, `proposed_qwen3_0.6b` | CPU, for development |

No GPU? Run the Qwen3-8B configs in Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mishi-Jha/evidence-grounded-info-extraction/blob/main/notebooks/colab_qwen3_8b.ipynb)

Full protocol for test results, once the configuration is frozen:

```bash
crf run    --config configs/proposed_qwen3_8b.yaml --split development
crf tune   --config configs/proposed_qwen3_8b.yaml --split development     # prints the threshold
crf run    --config configs/proposed_qwen3_8b.yaml --split test
crf submit --config configs/proposed_qwen3_8b.yaml --split test --threshold <value>
```

## Results

Full write-up: [project report (PDF)](docs/report/Evidence_Grounded_Clinical_IE_Report.pdf).

Macro-F1 as in the organisers' script, all 80 English development notes, Qwen3-8B with 4-bit weights:

| System | Macro-F1 | Precision, known values | Recall, known values |
|---|---|---|---|
| All `unknown` (no LLM) | 41.9 | – | 0.000 |
| Baseline | 48.1 | 0.317 | 0.805 |
| Vital-sign rules only (no LLM) | 51.8 | 0.922 | 0.148 |
| Proposed: raw model output | 52.2 | 0.300 | 0.840 |
| + validation | 53.5 | 0.311 | 0.852 |
| + abstention | 55.1 | 0.326 | 0.835 |
| **+ abstention + validation** | **56.6** | **0.339** | **0.850** |

What this shows, and what it does not:

* The full system is 8.5 points above the baseline, but the baseline did not get the vital-sign
  rules. Without any post-processing the gap is 4.1 points. `crf compare` gives both systems the
  rules and adds 95% paired bootstrap intervals; that result is not reported yet.
* The rules alone beat the baseline, and the full system is 4.8 points above them.
* Precision is low: about two of three filled-in values are wrong. The probabilities are also
  overconfident (calibration error 0.66).
* These are development scores in English. The test split and Italian have not been scored.

For reference, the paper reports 47.0 (English) and 53.9 (Italian) for its Qwen3-8B baseline on the
**test** split, so those numbers are not directly comparable with this table.

## Project layout

```
configs/                    one YAML file per experiment
src/crf_extraction/
  data/                     download, load and check the official format
  preprocessing.py          segments with exact offsets and sections
  retrieval/                embeddings, FAISS, bilingual cue words
  llm/                      Qwen3 backend with option scoring and prefix cache
  extraction/               baseline.py and evidence_grounded.py
  uncertainty.py            abstention, threshold tuning, calibration error
  validation.py             checks against the note
  evaluation/               official metric, diagnostics, submission file
  runner.py, cli.py         resumable runs and command line
docs/                       design decisions and the project report
notebooks/                  Colab notebook for the Qwen3-8B runs
tests/
```

To check the metric against the organisers' scorer, clone
[their repository](https://github.com/hltfbk/CRF-filling-CL4Health2026) and run `pytest` with
`CRF_OFFICIAL_REPO` set to its path.

## Data and safety

The notes are anonymised patient records. They are downloaded from the
[NLP-FBK organisation](https://huggingface.co/NLP-FBK) under the licences stated there, and
`data/` and `outputs/` are never committed. This is research code, not a medical device.

## References

* Ferrazzi, Ghosh, Lavelli, Magnini (2026). *Overview of the CRF 2026 Shared Task on Clinical Case
  Report Forms Filling.* [CL4Health 2026](https://aclanthology.org/2026.cl4health-1.22/).
* Yang et al. (2025). *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388).
