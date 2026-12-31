"""Public API for Yosr JSON Reliability Kit.

The scoring semantics live in ``yosr_json_kit._scoring``, which is a verbatim
copy of the scorer used for the published Yosr JSON Extractor 0.8B numbers.
This module adds file loading, prediction matching, slice scorecards and a
gold-vs-gold self-test on top of it, without changing any metric.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._scoring import (
    aggregate,
    exact_equal,
    flatten_leaves,
    get_slices,
    norm_val,
    score_row,
    strict_parse_json,
    validate_against_schema,
)

__all__ = [
    "SLICE_ORDER",
    "SELF_TEST_METRICS",
    "aggregate",
    "exact_equal",
    "flatten_leaves",
    "get_slices",
    "load_eval",
    "load_predictions",
    "norm_val",
    "score",
    "score_row",
    "score_rows",
    "scorecard",
    "self_test",
    "strict_parse_json",
    "validate_against_schema",
]

#: Slice names in the order used by the published scorecards.
SLICE_ORDER: Tuple[str, ...] = (
    "overall",
    "liquidai_en",
    "liquidai_ar",
    "synthetic_ar",
    "synthetic_mixed",
    "synthetic_en",
    "schemacast_shapes",
    "injection_traps",
)

#: Overall metrics that must be exactly 1.0 when gold is scored against itself.
SELF_TEST_METRICS: Tuple[str, ...] = (
    "json_valid_rate",
    "schema_valid_rate",
    "exact_match_rate",
    "field_f1",
    "null_precision",
    "null_recall",
    "numeric_and_iso_date_accuracy",
)

PathLike = Union[str, pathlib.Path]


def _read_jsonl(path: PathLike) -> List[Dict[str, Any]]:
    with pathlib.Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_eval(path: PathLike) -> List[Dict[str, Any]]:
    """Load an eval JSONL file. Each row needs ``id``, ``schema`` and ``extraction``."""
    return _read_jsonl(path)


def load_predictions(path: PathLike) -> Dict[str, str]:
    """Load predictions JSONL into ``{id: raw_prediction_text}``.

    The prediction text is read from ``prediction``; if that key is absent,
    ``response`` then ``output`` are tried, else the empty string (scored as
    invalid). Later rows with the same ``id`` overwrite earlier ones.
    """
    preds: Dict[str, str] = {}
    for item in _read_jsonl(path):
        preds[item["id"]] = (
            item.get("prediction")
            if "prediction" in item
            else (item.get("response") or item.get("output") or "")
        )
    return preds


def score(gold: Any, pred_raw: str, schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Score one raw model output.

    Two calling styles:

    * ``score(eval_row, pred_raw)`` where ``eval_row`` is a dict with
      ``schema`` and ``extraction`` (same as :func:`score_row`).
    * ``score(gold_extraction, pred_raw, schema)``.

    Returns the per-row counters (``json_ok``, ``schema_ok``, ``exact_ok``,
    ``tp``/``fp``/``fn``, ``null_*``, ``num_date_*``).
    """
    if schema is None:
        if not (isinstance(gold, Mapping) and "schema" in gold and "extraction" in gold):
            raise ValueError("pass schema=... or an eval row with 'schema' and 'extraction'")
        return score_row(dict(gold), pred_raw)
    return score_row({"schema": schema, "extraction": gold}, pred_raw)


def score_rows(
    eval_rows: Sequence[Mapping[str, Any]], preds: Mapping[str, str]
) -> List[Tuple[Mapping[str, Any], Dict[str, Any]]]:
    """Score every eval row. A missing prediction id is scored as the empty string."""
    return [(row, score_row(dict(row), preds.get(row["id"], ""))) for row in eval_rows]


def scorecard(
    eval_rows: Sequence[Mapping[str, Any]],
    preds: Mapping[str, str],
    slices: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate scores per slice.

    With ``slices=True`` (default) the result has the same keys and values as
    the original ``score_eval.py`` report: ``overall`` plus the seven named
    slices, always present, in :data:`SLICE_ORDER`. With ``slices=False`` only
    ``overall`` is returned.
    """
    by_slice: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SLICE_ORDER}
    for row, rs in score_rows(eval_rows, preds):
        for s in get_slices(dict(row)):
            by_slice[s].append(rs)
    report = {s: aggregate(scores) for s, scores in by_slice.items()}
    if not slices:
        return {"overall": report["overall"]}
    return report


def gold_predictions(eval_rows: Iterable[Mapping[str, Any]]) -> Dict[str, str]:
    """Serialize each gold ``extraction`` exactly as the original self-test does."""
    return {
        r["id"]: json.dumps(r["extraction"], ensure_ascii=False, separators=(",", ":"))
        for r in eval_rows
    }


def self_test(
    eval_rows: Sequence[Mapping[str, Any]],
) -> Tuple[bool, Dict[str, Dict[str, Any]], List[str]]:
    """Score gold targets against themselves.

    Returns ``(passed, report, failures)``. ``passed`` is True only if every
    metric in :data:`SELF_TEST_METRICS` is exactly ``1.0`` on ``overall``.
    """
    report = scorecard(eval_rows, gold_predictions(eval_rows))
    ov = report["overall"]
    failures = [m for m in SELF_TEST_METRICS if ov.get(m) != 1.0]
    return (not failures), report, failures
