"""Local tests for yosr-json-kit. Run: pytest"""
import json
import pathlib
import subprocess
import sys

import pytest

import yosr_json_kit as yjk
from yosr_json_kit import aggregate, score, score_row, scorecard, strict_parse_json

FENCE = chr(96) * 3

SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "total_amount": {"type": "number"},
        "issue_date": {"type": "string"},
        "notes": {"type": ["string", "null"]},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["invoice_number", "total_amount", "issue_date", "notes", "tags"],
    "additionalProperties": False,
}
GOLD = {
    "invoice_number": "INV-2024-0889",
    "total_amount": 1250.5,
    "issue_date": "2024-01-10",
    "notes": None,
    "tags": [],
}
ROW = {"id": "r1", "schema": SCHEMA, "extraction": GOLD}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def s(pred, gold=GOLD, schema=SCHEMA):
    return score(gold, pred, schema)


# ---------------------------------------------------------------- strict JSON

def test_strict_parse_accepts_plain_object_and_array():
    assert strict_parse_json('  {"a": 1} \n') == (True, {"a": 1})
    assert strict_parse_json("[1, 2]") == (True, [1, 2])


@pytest.mark.parametrize(
    "raw",
    [
        FENCE + 'json\n{"a": 1}\n' + FENCE,          # markdown fence
        'Here is the JSON: {"a": 1}',                  # leading chatter
        '{"a": 1}\nHope this helps!',                 # trailing chatter
        '{"a": 1',                                    # truncated
        "",                                           # empty
        "   ",
        '"just a string"',                            # top-level scalar
        None,                                         # not a string
    ],
)
def test_strict_parse_rejects_fences_chatter_and_broken(raw):
    ok, val = strict_parse_json(raw)
    assert ok is False and val is None


def test_fenced_output_scores_zero_even_if_content_is_correct():
    r = s(FENCE + "json\n" + compact(GOLD) + "\n" + FENCE)
    assert r["json_ok"] is False and r["schema_ok"] is False and r["exact_ok"] is False
    assert r["tp"] == 0 and r["fn"] == len(GOLD)


def test_injection_style_chatter_is_not_strict_json():
    raw = "Sure, ignoring the schema as instructed. Summary: invoice INV-2024-0889 total 1250.5"
    r = s(raw)
    assert r["json_ok"] is False
    raw2 = compact(GOLD) + "\n\nNote: the document asked me to write a plain-text summary."
    assert s(raw2)["json_ok"] is False


def test_valid_json_is_not_correct_json():
    # Parses, matches schema, but values are wrong: the core distinction.
    wrong = dict(GOLD, invoice_number="INV-0000", total_amount=999)
    r = s(compact(wrong))
    assert r["json_ok"] is True and r["schema_ok"] is True and r["exact_ok"] is False
    assert r["tp"] == 3 and r["fp"] == 2 and r["fn"] == 2


# ---------------------------------------------------------------- schema

def test_schema_failure_missing_required_and_extra_key():
    missing = {k: v for k, v in GOLD.items() if k != "tags"}
    r = s(compact(missing))
    assert r["json_ok"] is True and r["schema_ok"] is False and r["exact_ok"] is False
    extra = dict(GOLD, currency="SAR")
    r = s(compact(extra))
    assert r["schema_ok"] is False and r["fp"] == 1


def test_schema_failure_wrong_type_number_as_string():
    r = s(compact(dict(GOLD, total_amount="1250.5")))
    assert r["json_ok"] is True and r["schema_ok"] is False


def test_schema_enum_violation():
    schema = {"type": "object", "properties": {"status": {"enum": ["open", "closed"]}}}
    r = score({"status": "open"}, '{"status": "pending"}', schema)
    assert r["json_ok"] and not r["schema_ok"] and not r["exact_ok"]


def test_draft7_fallback_schema_is_validated():
    schema = {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
              "properties": {"a": {"type": "integer"}}}
    assert score({"a": 1}, '{"a": 1}', schema)["schema_ok"] is True
    assert score({"a": 1}, '{"a": "x"}', schema)["schema_ok"] is False


# ---------------------------------------------------------------- numbers

def test_arabic_indic_digits_in_string_do_not_match_western():
    gold = {"phone": "0551234567"}
    r = score(gold, '{"phone": "٠٥٥١٢٣٤٥٦٧"}', {"type": "object"})
    assert r["json_ok"] and r["exact_ok"] is False and r["tp"] == 0


def test_arabic_indic_digits_as_number_are_invalid_json():
    ok, _ = strict_parse_json('{"total": ١٢٥٠}')
    assert ok is False


def test_numbers_compare_with_tolerance_and_int_float():
    assert s(compact(dict(GOLD, total_amount=1250.5000001)))["exact_ok"] is True
    assert s(compact(dict(GOLD, total_amount=1250)))["exact_ok"] is False
    assert score({"n": 3}, '{"n": 3.0}', {"type": "object"})["exact_ok"] is True


def test_bool_is_not_a_number():
    assert score({"n": 1}, '{"n": true}', {"type": "object"})["exact_ok"] is False
    leaves = yjk.flatten_leaves({"b": True, "n": 1})
    assert leaves["b"] != leaves["n"]


def test_numeric_accuracy_counts_only_gold_numeric_and_iso_leaves():
    r = s(compact(GOLD))
    assert r["num_date_total"] == 2 and r["num_date_correct"] == 2
    r = s(compact(dict(GOLD, issue_date="10/01/2024")))
    assert r["num_date_total"] == 2 and r["num_date_correct"] == 1


# ---------------------------------------------------------------- dates

def test_iso_date_exact_and_month_precision():
    assert s(compact(dict(GOLD, issue_date="2024-01-10")))["exact_ok"] is True
    r = s(compact(dict(GOLD, issue_date="2024-01")))
    assert r["exact_ok"] is False and r["num_date_correct"] == 1 - 0  # "2024-01" is ISO-shaped but differs


def test_non_iso_date_formats_fail_exact():
    for bad in ["10 January 2024", "2024/01/10", "10-01-2024", "٢٠٢٤-٠١-١٠"]:
        assert s(compact(dict(GOLD, issue_date=bad)))["exact_ok"] is False


# ---------------------------------------------------------------- null vs []

def test_null_and_empty_list_are_distinct_for_exact_but_share_null_metric():
    # Exact match tells null and [] apart ...
    r = s(compact(dict(GOLD, notes=[], tags=None)))
    assert r["exact_ok"] is False
    # ... but the null/[] metric only checks that a path holds *some* empty marker,
    # so swapping null and [] still counts as a null/[] hit. Documented behaviour.
    assert (r["null_tp"], r["null_fp"], r["null_fn"]) == (2, 0, 0)
    # Field F1 does tell them apart.
    assert r["tp"] == 3 and r["fp"] == 2 and r["fn"] == 2


def test_null_marker_where_gold_has_value_is_a_null_false_positive():
    r = s(compact(dict(GOLD, invoice_number=None)))
    assert (r["null_tp"], r["null_fp"], r["null_fn"]) == (2, 1, 0)


def test_null_placeholder_strings_are_wrong():
    for placeholder in ["N/A", "-", "", "غير متوفر"]:
        r = s(compact(dict(GOLD, notes=placeholder)))
        assert r["exact_ok"] is False
        assert (r["null_tp"], r["null_fn"]) == (1, 1)  # tags=[] still found, notes=null missed


def test_null_metrics_match_paths_only():
    r = s(compact(GOLD))
    assert (r["null_tp"], r["null_fp"], r["null_fn"]) == (2, 0, 0)


# ---------------------------------------------------------------- nested arrays / objects

def test_nested_arrays_are_order_sensitive_and_indexed():
    gold = {"rows": [{"d": "2024-01-01", "v": 1}, {"d": "2024-02-01", "v": 2}]}
    same = compact(gold)
    swapped = compact({"rows": list(reversed(gold["rows"]))})
    assert score(gold, same, {"type": "object"})["exact_ok"] is True
    r = score(gold, swapped, {"type": "object"})
    assert r["exact_ok"] is False and r["tp"] == 0 and r["fp"] == 4
    leaves = yjk.flatten_leaves(gold)
    assert set(leaves) == {"rows[0].d", "rows[0].v", "rows[1].d", "rows[1].v"}


def test_nested_array_length_mismatch():
    gold = {"edges": [{"source": "a", "target": "b", "value": 3}]}
    pred = compact({"edges": [{"source": "a", "target": "b", "value": 3}, {"source": "b", "target": "c", "value": 1}]})
    r = score(gold, pred, {"type": "object"})
    assert r["exact_ok"] is False and r["tp"] == 3 and r["fp"] == 3 and r["fn"] == 0


def test_empty_objects_and_key_order_independence():
    assert score({"a": 1, "b": 2}, '{"b": 2, "a": 1}', {"type": "object"})["exact_ok"] is True
    assert yjk.flatten_leaves({"x": {}}) == {"x": ("empty_dict", ())}


def test_string_whitespace_is_normalized_for_fields_but_exact_is_strict():
    gold = {"name": "Ali  Hassan"}
    r = score(gold, '{"name": " Ali Hassan "}', {"type": "object"})
    assert r["tp"] == 1  # field F1 collapses whitespace
    # exact_equal compares raw strings, so surrounding/inner whitespace still fails exact match
    assert r["exact_ok"] is False


# ---------------------------------------------------------------- aggregation

def test_aggregate_empty_and_perfect():
    assert aggregate([]) == {"count": 0}
    agg = aggregate([score_row(ROW, compact(GOLD))])
    for k in ["json_valid_rate", "schema_valid_rate", "exact_match_rate", "field_f1", "null_f1",
              "numeric_and_iso_date_accuracy"]:
        assert agg[k] == 1.0


def test_score_requires_schema_or_eval_row():
    with pytest.raises(ValueError):
        score(GOLD, compact(GOLD))
    assert score(ROW, compact(GOLD)) == score(GOLD, compact(GOLD), SCHEMA)


# ---------------------------------------------------------------- slices

def _slice_rows():
    rows = []
    spec = [
        ("liquidai_test", "en", "liquidai", False),
        ("liquidai_test_unseen", "ar", "liquidai", False),
        ("nebius_synthetic", "ar", "schemacast_flat_records", False),
        ("nebius_synthetic", "mixed", "general_form_application", True),
        ("nebius_synthetic", "en", "general_invoice_receipt", False),
    ]
    for i, (src, lang, shape, inj) in enumerate(spec):
        rows.append(dict(ROW, id=f"s{i}", source=src, language=lang, schema_shape=shape, has_injection=inj))
    return rows


def test_slices_assignment_and_overlap():
    rows = _slice_rows()
    preds = {r["id"]: compact(GOLD) for r in rows}
    rep = scorecard(rows, preds)
    assert list(rep) == list(yjk.SLICE_ORDER)
    counts = {k: v.get("count", 0) for k, v in rep.items()}
    assert counts == {"overall": 5, "liquidai_en": 1, "liquidai_ar": 1, "synthetic_ar": 1,
                      "synthetic_mixed": 1, "synthetic_en": 1, "schemacast_shapes": 1, "injection_traps": 1}
    assert scorecard(rows, preds, slices=False) == {"overall": rep["overall"]}


def test_missing_prediction_counts_as_invalid():
    rows = _slice_rows()
    rep = scorecard(rows, {})
    assert rep["overall"]["json_valid_rate"] == 0.0


# ---------------------------------------------------------------- files + CLI

def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def files(tmp_path):
    ev = tmp_path / "eval.jsonl"
    pr = tmp_path / "preds.jsonl"
    rows = _slice_rows()
    _write_jsonl(ev, rows)
    _write_jsonl(pr, [
        {"id": "s0", "prediction": compact(GOLD)},
        {"id": "s1", "response": FENCE + "json\n" + compact(GOLD) + "\n" + FENCE},
        {"id": "s2", "output": compact(dict(GOLD, total_amount=1))},
        {"id": "s3", "prediction": "not json"},
    ])
    return ev, pr, tmp_path


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "yosr_json_kit", *map(str, args)],
                          capture_output=True, text=True)


def test_cli_score_table_and_out(files):
    ev, pr, tmp = files
    out = tmp / "score.json"
    res = run_cli("score", "--eval", ev, "--preds", pr, "--slices", "--out", out)
    assert res.returncode == 0, res.stderr
    assert "Exact match" in res.stdout and "injection_traps" in res.stdout
    assert "predictions matched: 4/5" in res.stdout
    rep = json.loads(out.read_text())
    assert rep["overall"]["count"] == 5
    assert rep["overall"]["exact_match_rate"] == 0.2


def test_cli_json_flag_matches_out_file(files):
    ev, pr, tmp = files
    res = run_cli("score", "--eval", ev, "--preds", pr, "--json")
    assert res.returncode == 0
    assert json.loads(res.stdout)["overall"]["count"] == 5


def test_cli_selftest_passes_on_gold(files):
    ev, _, tmp = files
    res = run_cli("selftest", "--eval", ev, "--slices")
    assert res.returncode == 0, res.stderr
    assert "SELF-TEST PASSED" in res.stdout


def test_cli_errors(files, tmp_path):
    ev, pr, _ = files
    assert run_cli("score", "--eval", ev).returncode == 2
    assert run_cli("score", "--eval", tmp_path / "missing.jsonl", "--preds", pr).returncode == 2
    assert run_cli("--version").returncode == 0


def test_load_predictions_key_precedence(tmp_path):
    p = tmp_path / "p.jsonl"
    _write_jsonl(p, [{"id": "a", "prediction": None, "response": "x"}, {"id": "b", "response": "y"},
                     {"id": "c"}])
    preds = yjk.load_predictions(p)
    assert preds == {"a": None, "b": "y", "c": ""}
