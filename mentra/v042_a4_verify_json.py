"""V0.42 a4 JSON integrity gate: all benchmark JSON except 3 owner-quarantined originals.

Also validates every JSON touched by the current commit, anywhere in the repo.
This checker is read-only: no optimizer, no import of torch, no rewritten files.
"""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
KNOWN_TRUNCATED={
    "benchmarks/v0.37_results.json",
    "benchmarks/v0.39_frozen_T1.json",
    "benchmarks/v0.40_heldout_symbol_sets.json",
}

def check(path, result_json=False):
    rel=path.relative_to(ROOT).as_posix()
    raw=path.read_bytes()
    assert raw.strip().endswith((b"}",b"]")), ("INCOMPLETE_JSON_TERMINATOR",rel)
    value=json.loads(raw)
    if rel=="benchmarks/v0.40_heldout_symbol_sets_repaired.json":
        expected={"train_repeat":98,"heldout_repeat":34,"train_cycle3":990,
                  "heldout_cycle3":330,"heldout_unordered_pairs":17,
                  "heldout_unordered_triples":55,"t2_seen_repeat_pairs":24}
        assert isinstance(value,dict) and len(value)==8
        assert all(len(value[k])==n for k,n in expected.items()),"REPAIRED_KEY_COUNT_FAIL"
    if rel.startswith("benchmarks/v0.42_runs/") and path.name.startswith("seed"):
        assert isinstance(value,dict) and value.get("version")=="V0.42"
        assert raw.count(b"\n")==1 and raw.endswith(b"\n"),("NOT_ONE_LINE",rel)
        assert value.get("amendment")=="a4",("WRONG_VERSION",rel)
    return len(raw)

def changed_json():
    try:
        result=subprocess.run(["git","diff-tree","--no-commit-id","--name-only","-r","HEAD"],
                              cwd=ROOT,check=True,text=True,capture_output=True)
        names=result.stdout.splitlines()
    except subprocess.CalledProcessError:
        names=[]
    return [ROOT / p for p in names if p.endswith(".json") and (ROOT / p).exists()]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--strict",action="store_true")
    args=parser.parse_args()
    files=sorted(set((ROOT/"benchmarks").rglob("*.json"))|set(changed_json()))
    passed,errors,quarantined=[],[],[]
    for path in files:
        rel=path.relative_to(ROOT).as_posix()
        if rel in KNOWN_TRUNCATED:
            quarantined.append(rel)
            continue
        try:
            size=check(path)
            passed.append({"path":rel,"bytes":size})
        except Exception as e:
            errors.append({"path":rel,"error":str(e)})
    print(json.dumps({"scope":"benchmarks/**/*.json and JSON files in latest commit",
                      "checked":len(passed),"quarantined":quarantined,"failures":errors},
                     separators=(",",":")))
    if args.strict and errors:
        raise SystemExit("NEW_OR_NONQUARANTINED_JSON_INTEGRITY_FAILED")
    print("INTEGRITY_SWEEP_PASS" if not errors else "INTEGRITY_SWEEP_HAS_ERRORS")

if __name__=="__main__":
    main()
