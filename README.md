# Yosr JSON Reliability Kit

[![PyPI](https://img.shields.io/pypi/v/yosr-json-kit)](https://pypi.org/project/yosr-json-kit/) [![Python](https://img.shields.io/pypi/pyversions/yosr-json-kit)](https://pypi.org/project/yosr-json-kit/) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Valid JSON is not correct JSON.** A model can return output that parses as JSON
almost every time and still extract the wrong values. This kit scores raw model
outputs for JSON Schema extraction and reports both, side by side.

On the frozen 574-prompt held-out set of
[YosrAI/yosr-json-extract-qwen3.5-0.8b](https://huggingface.co/YosrAI/yosr-json-extract-qwen3.5-0.8b),
the base `Qwen/Qwen3.5-0.8B` produced **94.08% valid JSON** but only
**15.16% exact match**. After LoRA fine-tuning the same model reached
**100.00% valid JSON** and **68.29% exact match**. A check that only asks
"does it parse?" would have called the base model nearly solved.

| Metric (574 prompts) | Base Qwen3.5-0.8B | LoRA v1 |
|---|---:|---:|
| JSON valid (strict) | 94.08% | 100.00% |
| Schema valid | 62.72% | 98.95% |
| Exact match | 15.16% | 68.29% |
| Field F1 | 72.09% | 94.55% |
| Null / `[]` F1 | 33.77% | 92.67% |
| Numeric + ISO-date accuracy | 75.10% | 95.17% |

These numbers are reproduced exactly by this package from the original
prediction files (see [Reproducing the model-card numbers](#reproducing-the-model-card-numbers)).

## Install

```bash
pip install yosr-json-kit
```

Python 3.11 or newer. The only runtime dependency is `jsonschema`. No model,
GPU, or network access is needed: the kit only scores files you already have.

## Command line

```bash
# Score predictions against an eval set, with the per-slice breakdown
yosr-json score --eval heldout_eval.jsonl --preds preds.jsonl --slices

# Also write the JSON scorecard
yosr-json score --eval heldout_eval.jsonl --preds preds.jsonl --out scorecard.json

# Check the scorer itself: gold scored against gold must be 100%
yosr-json selftest --eval heldout_eval.jsonl
```

Example output on the LoRA v1 predictions:

```text
slice                  n    JSON valid  Schema valid   Exact match      Field F1    Null/[] F1  Num/ISO-date
------------------------------------------------------------------------------------------------------------
overall              574       100.00%        98.95%        68.29%        94.55%        92.67%        95.17%
liquidai_en          402       100.00%        98.76%        78.36%        97.53%        93.40%        99.25%
...
```

Other options: `--json` prints the JSON scorecard instead of the table, and
`--per-row` adds one line per eval row showing which checks passed.

### File formats

Eval JSONL, one row per prompt (extra fields are ignored):

```json
{"id": "inv-001", "schema": {"type": "object", "properties": {"total": {"type": "number"}}}, "extraction": {"total": 1250.5}}
```

Predictions JSONL, one row per prompt, with the raw model output as text:

```json
{"id": "inv-001", "prediction": "{\"total\": 1250.5}"}
```

`response` or `output` are accepted instead of `prediction`. Rows are matched
by `id`; a missing prediction counts as invalid.

The bundled `examples/` folder has 8 held-out rows with the original Base and
LoRA outputs, so you can try it right away:

```bash
yosr-json score --eval examples/sample_eval.jsonl --preds examples/sample_preds_base.jsonl --slices
yosr-json score --eval examples/sample_eval.jsonl --preds examples/sample_preds_lora.jsonl --slices
```

## Python API

```python
from yosr_json_kit import load_eval, load_predictions, score, scorecard, strict_parse_json

ok, value = strict_parse_json('{"total": 1250.5}')

row_score = score({"total": 1250.5}, '{"total": 1250.5}', {"type": "object"})
# or: score(eval_row, raw_output) when eval_row has "schema" and "extraction"

report = scorecard(load_eval("heldout_eval.jsonl"), load_predictions("preds.jsonl"))
print(report["overall"]["exact_match_rate"])
```

## What is measured

Short version; the precise rules are in [docs/metrics.md](docs/metrics.md).

| Metric | Question it answers |
|---|---|
| JSON valid | Is the raw output exactly one JSON object or array, with no fences or chatter? |
| Schema valid | Does that JSON satisfy the requested JSON Schema? |
| Exact match | Is the whole value equal to the gold extraction? |
| Field F1 | What share of individual leaf values (path + value) are right? |
| Null / `[]` F1 | Are missing values marked with `null` / `[]` exactly where the gold has them? |
| Numeric + ISO-date accuracy | Are gold numbers and ISO dates reproduced at the same path? |

Outputs are scored as produced. The kit never strips fences or pulls JSON out
of surrounding text, because doing so would hide exactly the failures it is
meant to show.

## Reproducing the model-card numbers

The held-out eval is published with the training dataset:

```bash
pip install -U huggingface_hub
hf download YosrAI/yosr-json-extract-sft heldout_eval.jsonl --repo-type dataset --local-dir data
yosr-json selftest --eval data/heldout_eval.jsonl
```

The Base and LoRA prediction files are not redistributed here. With those two
files, `yosr-json score --eval data/heldout_eval.jsonl --preds <preds>.jsonl --out score.json`
writes a scorecard identical to the one from the original scorer.

| Slice | n | Exact, Base | Exact, LoRA v1 | Field F1, Base | Field F1, LoRA v1 |
|---|---:|---:|---:|---:|---:|
| overall | 574 | 15.16% | 68.29% | 72.09% | 94.55% |
| liquidai_en | 402 | 17.16% | 78.36% | 76.64% | 97.53% |
| liquidai_ar | 41 | 12.20% | 63.41% | 68.17% | 93.57% |
| synthetic_ar | 70 | 7.14% | 42.86% | 62.08% | 90.85% |
| synthetic_mixed | 34 | 11.76% | 26.47% | 61.85% | 85.58% |
| synthetic_en | 27 | 14.81% | 44.44% | 69.62% | 89.28% |
| schemacast_shapes | 55 | 9.09% | 36.36% | 59.86% | 86.75% |
| injection_traps | 17 | 11.76% | 29.41% | 57.96% | 88.80% |

## Notebook

`notebooks/yosr_json_reliability_kit.ipynb` runs the published Q4_K_M GGUF of
the 0.8B extractor (and the base model) on a slice of the held-out set with
`llama-cpp-python`, then scores both with this kit.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[test]"
.venv/bin/python -m pytest
```

Tests run locally only.

## Data attribution

The 574-row held-out eval used for the numbers above, and the 8 example rows in
`examples/`, come from
[YosrAI/yosr-json-extract-sft](https://huggingface.co/datasets/YosrAI/yosr-json-extract-sft)
(Apache-2.0): 443 rows from the `test` and `test_unseen` splits of
[LiquidAI/structured-extraction](https://huggingface.co/datasets/LiquidAI/structured-extraction)
(Apache-2.0), plus 131 synthetic Arabic, mixed Arabic/English and English rows
created by Yosr AI.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
