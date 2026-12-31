"""Yosr JSON Reliability Kit: separate "parses as JSON" from "extracted the right values"."""
from importlib.metadata import PackageNotFoundError, version as _version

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
from .api import (
    SELF_TEST_METRICS,
    SLICE_ORDER,
    load_eval,
    load_predictions,
    score,
    score_rows,
    scorecard,
    self_test,
)

try:
    __version__ = _version("yosr-json-kit")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.0.0+unknown"

__all__ = [
    "SELF_TEST_METRICS",
    "SLICE_ORDER",
    "__version__",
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
