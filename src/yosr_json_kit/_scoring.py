#!/usr/bin/env python3
"""Core scoring functions, copied verbatim from Yosr JSON Extractor 0.8B
``scripts/score_eval.py`` (the scorer behind the published model-card numbers).

Do not change the behaviour of these functions without re-running the
reproduction check against the frozen 574-row held-out predictions.
"""
import json
import pathlib
import re
from typing import Any, Dict, List, Tuple

import jsonschema
from jsonschema import Draft7Validator, Draft202012Validator

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")
FENCE = chr(96) * 3


def strict_parse_json(raw: str) -> Tuple[bool, Any]:
    if not isinstance(raw, str):
        return False, None
    s = raw.strip()
    if not s:
        return False, None
    if FENCE in s:
        return False, None
    if not ((s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))):
        return False, None
    try:
        return True, json.loads(s)
    except Exception:
        return False, None


def validate_against_schema(obj: Any, schema: Dict[str, Any]) -> bool:
    try:
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(obj)
        return True
    except jsonschema.SchemaError:
        try:
            Draft7Validator.check_schema(schema)
            Draft7Validator(schema).validate(obj)
            return True
        except Exception:
            return False
    except Exception:
        return False


def norm_val(v: Any) -> Any:
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", round(float(v), 6))
    if isinstance(v, str):
        return ("str", re.sub(r"\s+", " ", v.strip()))
    if v is None:
        return ("null", None)
    if isinstance(v, list) and len(v) == 0:
        return ("empty_list", ())
    return ("other", json.dumps(v, sort_keys=True, ensure_ascii=False))


def flatten_leaves(obj: Any, prefix: str = "") -> Dict[str, Any]:
    leaves: Dict[str, Any] = {}
    if isinstance(obj, dict):
        if not obj:
            leaves[prefix or "$"] = ("empty_dict", ())
        else:
            for k, v in obj.items():
                p = f"{prefix}.{k}" if prefix else k
                leaves.update(flatten_leaves(v, p))
    elif isinstance(obj, list):
        if len(obj) == 0:
            leaves[prefix or "$"] = ("empty_list", ())
        else:
            for i, item in enumerate(obj):
                p = f"{prefix}[{i}]"
                leaves.update(flatten_leaves(item, p))
    else:
        leaves[prefix or "$"] = norm_val(obj)
    return leaves


def exact_equal(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-6
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(exact_equal(x, y) for x, y in zip(a, b))
    return a == b


def score_row(gold_row: Dict[str, Any], pred_raw: str) -> Dict[str, Any]:
    schema = gold_row["schema"]
    gold = gold_row["extraction"]
    gold_leaves = flatten_leaves(gold)

    json_ok, pred = strict_parse_json(pred_raw)
    schema_ok = validate_against_schema(pred, schema) if json_ok else False
    exact_ok = exact_equal(pred, gold) if json_ok else False

    pred_leaves = flatten_leaves(pred) if json_ok else {}

    gold_items = set(gold_leaves.items())
    pred_items = set(pred_leaves.items())
    tp = len(gold_items & pred_items)
    fp = len(pred_items - gold_items)
    fn = len(gold_items - pred_items)

    null_types = {("null", None), ("empty_list", ())}
    gold_nulls = {p for p, v in gold_leaves.items() if v in null_types}
    pred_nulls = {p for p, v in pred_leaves.items() if v in null_types}
    null_tp = len(gold_nulls & pred_nulls)
    null_fp = len(pred_nulls - gold_nulls)
    null_fn = len(gold_nulls - pred_nulls)

    num_date_total = 0
    num_date_correct = 0
    for p, gv in gold_leaves.items():
        is_num = gv[0] == "num"
        is_iso = gv[0] == "str" and isinstance(gv[1], str) and bool(ISO_DATE_RE.match(gv[1]))
        if is_num or is_iso:
            num_date_total += 1
            if pred_leaves.get(p) == gv:
                num_date_correct += 1

    return {
        "json_ok": json_ok,
        "schema_ok": schema_ok,
        "exact_ok": exact_ok,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "null_tp": null_tp,
        "null_fp": null_fp,
        "null_fn": null_fn,
        "num_date_total": num_date_total,
        "num_date_correct": num_date_correct,
    }


def aggregate(row_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(row_scores)
    if n == 0:
        return {"count": 0}
    tp = sum(r["tp"] for r in row_scores)
    fp = sum(r["fp"] for r in row_scores)
    fn = sum(r["fn"] for r in row_scores)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    ntp = sum(r["null_tp"] for r in row_scores)
    nfp = sum(r["null_fp"] for r in row_scores)
    nfn = sum(r["null_fn"] for r in row_scores)
    n_prec = ntp / (ntp + nfp) if (ntp + nfp) else 1.0
    n_rec = ntp / (ntp + nfn) if (ntp + nfn) else 1.0
    n_f1 = (2 * n_prec * n_rec / (n_prec + n_rec)) if (n_prec + n_rec) else 0.0

    nd_tot = sum(r["num_date_total"] for r in row_scores)
    nd_cor = sum(r["num_date_correct"] for r in row_scores)
    nd_acc = nd_cor / nd_tot if nd_tot else 1.0

    return {
        "count": n,
        "json_valid_rate": round(sum(r["json_ok"] for r in row_scores) / n, 4),
        "schema_valid_rate": round(sum(r["schema_ok"] for r in row_scores) / n, 4),
        "exact_match_rate": round(sum(r["exact_ok"] for r in row_scores) / n, 4),
        "field_precision": round(prec, 4),
        "field_recall": round(rec, 4),
        "field_f1": round(f1, 4),
        "null_precision": round(n_prec, 4),
        "null_recall": round(n_rec, 4),
        "null_f1": round(n_f1, 4),
        "numeric_and_iso_date_accuracy": round(nd_acc, 4),
        "null_support": ntp + nfn,
        "num_date_support": nd_tot,
    }


def get_slices(row: Dict[str, Any]) -> List[str]:
    slices = ["overall"]
    src = row.get("source", "")
    lang = row.get("language", "")
    shape = row.get("schema_shape", "")
    if src.startswith("liquidai_") and lang == "en":
        slices.append("liquidai_en")
    elif src.startswith("liquidai_") and lang == "ar":
        slices.append("liquidai_ar")
    elif src == "nebius_synthetic" and lang == "ar":
        slices.append("synthetic_ar")
    elif src == "nebius_synthetic" and lang == "mixed":
        slices.append("synthetic_mixed")
    elif src == "nebius_synthetic" and lang == "en":
        slices.append("synthetic_en")
    if str(shape).startswith("schemacast_"):
        slices.append("schemacast_shapes")
    if row.get("has_injection"):
        slices.append("injection_traps")
    return slices
