"""Command-line interface: ``yosr-json score`` and ``yosr-json selftest``."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .api import (
    SLICE_ORDER,
    load_eval,
    load_predictions,
    score_rows,
    scorecard,
    self_test,
)

COLUMNS = [
    ("json_valid_rate", "JSON valid"),
    ("schema_valid_rate", "Schema valid"),
    ("exact_match_rate", "Exact match"),
    ("field_f1", "Field F1"),
    ("null_f1", "Null/[] F1"),
    ("numeric_and_iso_date_accuracy", "Num/ISO-date"),
]


def _pct(v: Optional[float]) -> str:
    return "   n/a" if v is None else f"{100 * v:6.2f}%"


def format_table(report: Dict[str, Dict[str, Any]], slices: bool) -> str:
    names = [s for s in SLICE_ORDER if s in report] if slices else ["overall"]
    head = f"{'slice':<18}{'n':>6}  " + "  ".join(f"{label:>12}" for _, label in COLUMNS)
    lines = [head, "-" * len(head)]
    for s in names:
        m = report[s]
        if not m.get("count"):
            lines.append(f"{s:<18}{0:>6}  " + "  ".join(f"{'n/a':>12}" for _ in COLUMNS))
            continue
        lines.append(
            f"{s:<18}{m['count']:>6}  " + "  ".join(f"{_pct(m.get(k)):>12}" for k, _ in COLUMNS)
        )
    return "\n".join(lines)


def _prediction_coverage(eval_rows: List[Dict[str, Any]], preds: Dict[str, str]) -> str:
    ids = {r["id"] for r in eval_rows}
    matched = sum(1 for r in eval_rows if r["id"] in preds)
    extra = len(set(preds) - ids)
    return f"predictions matched: {matched}/{len(eval_rows)} eval ids, {extra} extra prediction ids ignored"


def _write_json(path: str, report: Dict[str, Any]) -> None:
    # Same serialization as the original score_eval.py --out.
    pathlib.Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_score(args: argparse.Namespace) -> int:
    eval_rows = load_eval(args.eval)
    preds = load_predictions(args.preds)
    report = scorecard(eval_rows, preds, slices=True)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"yosr-json {__version__}  eval={args.eval}  preds={args.preds}")
        print(_prediction_coverage(eval_rows, preds))
        print()
        print(format_table(report, slices=args.slices))
        if args.per_row:
            print()
            print(f"{'id':<32}{'slice':<40}{'json':>6}{'schema':>8}{'exact':>7}{'tp':>6}{'fp':>6}{'fn':>6}")
            for row, rs in score_rows(eval_rows, preds):
                from .api import get_slices

                sl = ",".join(s for s in get_slices(dict(row)) if s != "overall")
                print(
                    f"{str(row['id']):<32}{sl:<40}"
                    f"{('ok' if rs['json_ok'] else 'FAIL'):>6}"
                    f"{('ok' if rs['schema_ok'] else 'FAIL'):>8}"
                    f"{('ok' if rs['exact_ok'] else 'FAIL'):>7}"
                    f"{rs['tp']:>6}{rs['fp']:>6}{rs['fn']:>6}"
                )
    if args.out:
        _write_json(args.out, report)
        if not args.json:
            print(f"\nwrote JSON scorecard: {args.out}")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    eval_rows = load_eval(args.eval)
    passed, report, failures = self_test(eval_rows)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"yosr-json {__version__}  selftest  eval={args.eval}  ({len(eval_rows)} rows, gold vs gold)")
        print()
        print(format_table(report, slices=args.slices))
    if args.out:
        _write_json(args.out, report)
    if passed:
        print("SELF-TEST PASSED: 100.0% across all metrics!")
        return 0
    ov = report["overall"]
    for m in failures:
        print(f"SELF-TEST FAILED on {m}: {ov.get(m)}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yosr-json",
        description="Score JSON extraction outputs: valid JSON vs schema-valid vs actually correct values.",
    )
    p.add_argument("--version", action="version", version=f"yosr-json {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("score", help="Score a predictions JSONL against an eval JSONL")
    s.add_argument("--eval", required=True, help="Eval JSONL with id, schema, extraction (and slice fields)")
    s.add_argument("--preds", required=True, help="Predictions JSONL with id and prediction (or response/output)")
    s.add_argument("--out", help="Write the JSON scorecard (same format as the original scorer) to this path")
    s.add_argument("--slices", action="store_true", help="Show the per-slice breakdown in the table")
    s.add_argument("--per-row", action="store_true", help="Also print one line per eval row")
    s.add_argument("--json", action="store_true", help="Print the JSON scorecard instead of the table")
    s.set_defaults(func=cmd_score)

    t = sub.add_parser("selftest", help="Score gold targets against themselves (must be 100%%)")
    t.add_argument("--eval", required=True, help="Eval JSONL with id, schema, extraction")
    t.add_argument("--out", help="Write the JSON scorecard to this path")
    t.add_argument("--slices", action="store_true", help="Show the per-slice breakdown in the table")
    t.add_argument("--json", action="store_true", help="Print the JSON scorecard instead of the table")
    t.set_defaults(func=cmd_selftest)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"yosr-json: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
