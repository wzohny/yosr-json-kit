# Metric definitions

These are the exact rules implemented by `yosr-json-kit`. The core functions in
`src/yosr_json_kit/_scoring.py` are a verbatim copy of `scripts/score_eval.py`
from the Yosr JSON Extractor 0.8B project, the scorer that produced the numbers
on the [model card](https://huggingface.co/YosrAI/yosr-json-extract-qwen3.5-0.8b).
Rescoring the frozen Base and LoRA v1 predictions with this package produces
byte-identical scorecard JSON (see the README).

## Inputs

- **Eval JSONL**: one row per prompt with at least `id`, `schema` (a JSON Schema)
  and `extraction` (the gold JSON value). Slice fields `source`, `language`,
  `schema_shape` and `has_injection` are optional and only used for slices.
- **Predictions JSONL**: one row per prompt with `id` and the raw model output
  text in `prediction`. If `prediction` is absent, `response` is used, then
  `output`, else the empty string. Predictions are matched to eval rows by
  `id`. An eval row with no prediction is scored as an empty output (invalid
  JSON). Extra prediction ids are ignored.

The raw output is scored **as the model produced it**. Nothing is repaired,
unfenced, or extracted from surrounding text.

## Per-row checks

### JSON valid (strict)
`strict_parse_json(raw)` returns true only if all of these hold:

1. the output is a string and is not empty after stripping whitespace;
2. it contains no markdown code fence (three backticks) anywhere;
3. the stripped text starts with `{` and ends with `}`, or starts with `[`
   and ends with `]`;
4. `json.loads` parses it without error.

So prose before or after the JSON, fenced JSON, truncated JSON, and top-level
scalars or strings are all **not** JSON valid. If a row is not JSON valid, it is
also not schema valid and not an exact match, it contributes no predicted
leaves, and every gold leaf counts as a miss.

### Schema valid
The parsed value is validated against the row's `schema` with
`jsonschema.Draft202012Validator`. If the schema itself is not a valid
Draft 2020-12 schema, `Draft7Validator` is tried. Any validation error, or a
schema that is invalid under both drafts, makes the row schema-invalid.

### Exact match
The parsed value must equal the gold `extraction` under `exact_equal`:

- booleans match only booleans with the same value (`true` never equals `1`);
- numbers match if `abs(a - b) <= 1e-6`, so `3` equals `3.0`;
- objects match if they have the same set of keys and every value matches
  (key order does not matter);
- arrays match if they have the same length and items match pairwise **in
  order**;
- everything else (strings, `null`) must be equal exactly, including
  whitespace, letter case and digit script.

### Leaves and field F1
`flatten_leaves` turns a JSON value into a map from path to normalized leaf:

- object keys extend the path with `.` (`summary.total`); array items extend it
  with `[i]` (`rows[0].v`);
- an empty object is a leaf `("empty_dict", ())`, an empty array is a leaf
  `("empty_list", ())`;
- scalars are normalized by `norm_val`: booleans `("bool", v)`; numbers
  `("num", round(float(v), 6))`; strings `("str", s)` with leading/trailing
  whitespace stripped and internal whitespace runs collapsed to one space;
  `null` is `("null", None)`.

A leaf is the pair (path, normalized value). Over all rows, a predicted leaf
that is also a gold leaf is a true positive, a predicted leaf that is not gold
is a false positive, and a gold leaf that was not predicted is a false
negative. Counts are **micro-averaged** (summed over rows, then divided):

- precision = TP / (TP + FP), or 1.0 if TP + FP = 0
- recall = TP / (TP + FN), or 1.0 if TP + FN = 0
- F1 = 2PR / (P + R), or 0.0 if P + R = 0

Because array leaves carry their index, reordering an array counts every moved
leaf as wrong.

### Null / `[]` F1
Looks only at **paths**:

- gold null paths = paths whose gold leaf is `null` or `[]`;
- predicted null paths = paths whose predicted leaf is `null` or `[]`.

TP, FP and FN are computed on these path sets and micro-averaged like field F1.
This measures whether the model puts an empty marker where the gold has one,
and does not put one where the gold has a value. It does **not** distinguish
`null` from `[]` at the same path; exact match and field F1 do.

### Numeric + ISO-date accuracy
For every gold leaf that is a number, or a string matching
`^\d{4}-\d{2}(-\d{2})?$` (`YYYY-MM` or `YYYY-MM-DD`), count it correct if the
predicted leaf at the same path is identical after normalization. Accuracy =
correct / total over all rows, or 1.0 if there are no such gold leaves. Other
date shapes (for example `2024/01/10` or `10 January 2024`) are not counted in
the denominator, but they still fail exact match against an ISO gold date.

## Aggregation and rounding

Every rate is computed on unrounded counts and then rounded to 4 decimal
places (`round(x, 4)`), which is two decimals when shown as a percentage.
Rounding is Python's round-half-to-even.

## Slices

Each row belongs to `overall` and to any of these that apply:

| Slice | Rule |
|---|---|
| `liquidai_en` | `source` starts with `liquidai_` and `language == "en"` |
| `liquidai_ar` | `source` starts with `liquidai_` and `language == "ar"` |
| `synthetic_ar` | `source == "nebius_synthetic"` and `language == "ar"` |
| `synthetic_mixed` | `source == "nebius_synthetic"` and `language == "mixed"` |
| `synthetic_en` | `source == "nebius_synthetic"` and `language == "en"` |
| `schemacast_shapes` | `schema_shape` starts with `schemacast_` |
| `injection_traps` | `has_injection` is true |

`schemacast_shapes` and `injection_traps` overlap the synthetic slices. All
eight keys are always present in the JSON scorecard; a slice with no rows is
reported as `{"count": 0}`.

For eval sets that do not use these source names, every row still lands in
`overall`, and the named slices are simply empty.

## Self-test

`yosr-json selftest` serializes each gold `extraction` with
`json.dumps(extraction, ensure_ascii=False, separators=(",", ":"))`, scores it
as the prediction, and requires these overall metrics to be exactly `1.0`:
JSON valid, schema valid, exact match, field F1, null precision, null recall,
and numeric + ISO-date accuracy. Exit code 0 means pass, 1 means fail.
