# Changelog

## 0.1.0 - 2026-12-31

First release.

- Scoring library extracted from the Yosr JSON Extractor 0.8B evaluator, with
  identical results: strict JSON validity, schema validity, exact match,
  field F1, null / `[]` F1, numeric + ISO-date accuracy, and slice breakdowns.
- Command line `yosr-json` with `score` (table, `--slices`, `--per-row`,
  `--json`, `--out`) and `selftest` (gold vs gold must be 100%).
- Metric definitions in `docs/metrics.md`.
- Example rows with original Base and LoRA outputs in `examples/`.
- Kaggle notebook that runs the published 0.8B GGUF and scores it with the kit.
