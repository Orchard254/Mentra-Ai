"""Read-only integrity sweep of all benchmarks/**/*.json. No model import or training."""
from __future__ import annotations
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT = BENCH / "v0.42_a4_integrity_sweep_2026-11-05.json"
EXPECTED = {
    "v0.40_heldout_symbol_sets_repaired.json": {
        "train_repeat": 98, "heldout_repeat": 34, "train_cycle3": 990,
        "heldout_cycle3": 330, "heldout_unordered_pairs": 17,
        "heldout_unordered_triples": 55, "t2_seen_repeat_pairs": 24
    }
}

def inspect(path: Path):
    raw = path.read_bytes()
    row = {
        "path": str(path.relative_to(ROOT)), "bytes": len(raw),
        "ends_with_json_closer": raw.rstrip().endswith((b"}", b"]"))
    }
    try:
        obj = json.loads(raw)
        row["json_parse"] = "PASS"
        row["root_type"] = type(obj).__name__
        if isinstance(obj, dict):
            row["key_count"] = len(obj)
            row["keys"] = list(obj)
            if path.name in EXPECTED:
                requirements = EXPECTED[path.name]
                invalid = {k:{"expected":n,"observed":len(obj.get(k,[]))}
                           for k,n in requirements.items() if len(obj.get(k,[]))!=n}
                if len(obj)!=8: invalid["root_key_count"] = {"expected":8,"observed":len(obj)}
                if invalid: row["semantic_warnings"] = invalid
        if not row["ends_with_json_closer"]:
            row["looks_truncated"] = True
    except (UnicodeError, ValueError) as exc:
        row["json_parse"] = "FAIL"
        row["error"] = str(exc)
        row["looks_truncated"] = not row["ends_with_json_closer"]
        row["tail_repr"] = repr(raw[-100:])
    return row

def main():
    files = sorted(BENCH.rglob("*.json"))
    rows = [inspect(p) for p in files if p != OUT]
    failed = [x for x in rows if x.get("json_parse")!="PASS"]
    suspect = [x for x in rows if x.get("looks_truncated") or x.get("semantic_warnings")]
    summary = {
        "date":"2026-11-05", "source":"read-only checkout of GitHub repository",
        "scanned_json_files":len(rows), "parse_success":len(rows)-len(failed),
        "parse_failure_count":len(failed), "suspect_count":len(suspect),
        "failures":failed, "suspects":suspect,
        "files":rows,
        "no_training_executed":True,
        "decision":"INVESTIGATE_SUSPECTS_BEFORE_TRAINING"
    }
    OUT.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({
        "scanned_json_files":summary["scanned_json_files"],
        "parse_success":summary["parse_success"],
        "parse_failure_count":summary["parse_failure_count"],
        "suspect_count":summary["suspect_count"],
        "failures":failed,"suspects":suspect},indent=2))
    print("INTEGRITY_REPORT_PATH",OUT.relative_to(ROOT))

if __name__ == "__main__":
    main()
