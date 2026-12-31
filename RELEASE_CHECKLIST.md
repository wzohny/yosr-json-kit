# Release checklist for yosr-json-kit 0.1.0

Prepared on 2026-12-31. Nothing below has been published or made public yet.

## Already done

- [x] Library, CLI `yosr-json`, local tests, docs, examples, Kaggle notebook
- [x] Rescoring the frozen Base and LoRA v1 predictions reproduces the model-card numbers, and the JSON scorecards are byte-identical to the original `score_eval.py` output
- [x] `uv build` produced `dist/yosr_json_kit-0.1.0-py3-none-any.whl` and `dist/yosr_json_kit-0.1.0.tar.gz`; `twine check` passed
- [x] The wheel was installed in a fresh virtual environment and `yosr-json selftest` passed on the 574-row held-out set
- [x] PyPI name `yosr-json-kit` is reserved by the `0.0.1` placeholder

## Before publishing

- [ ] Review the README, `docs/metrics.md` and the notebook
- [ ] Rebuild if anything changed: `uv build && twine check dist/*`

## Publish (you)

```bash
cd /Users/waelzohny/work/yosrai_space/yosr-json-kit
twine upload dist/*
```

- [ ] Check https://pypi.org/project/yosr-json-kit/ shows 0.1.0
- [ ] In a fresh environment: `pip install yosr-json-kit==0.1.0 && yosr-json --version`

## Make the repo public (you)

- [ ] `gh repo edit wzohny/yosr-json-kit --visibility public` (only after you are happy with the contents)
- [ ] Optional: tag the release, `git tag v0.1.0 && git push origin v0.1.0`

## Link from the model card (you)

- [ ] Add one line to the README of `YosrAI/yosr-json-extract-qwen3.5-0.8b`, for example under Evaluation:
      `Scored with [Yosr JSON Reliability Kit](https://github.com/wzohny/yosr-json-kit) (`pip install yosr-json-kit`).`

## Kaggle (optional)

- [ ] The notebook `wzohny/yosr-json-reliability-kit` and the wheel dataset `wzohny/yosr-json-kit-dist` are private. Make them public when you want.
- [ ] After 0.1.0 is on PyPI, the notebook installs it from PyPI and no longer needs the wheel dataset.
