"""Run Mentra V46 *development-only* preflight against genuine repository imports.

This is a diagnostic and not a fresh-seed experiment, success certification, or
substitute for the frozen preregistration. It never references reserved seed IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCKED_BLOBS = {
    "docs/research/NATIVE_VERIFIER_FEEDBACK_V46_PREREG_2026-11-10.md": "b445532b01f043320279722e26c273bf5c7ddb22",
    "mentra/native_verifier_feedback_v46.py": "c5b718c71f11665702692fc444f6be980ea2c41d",
    "tests/test_native_verifier_feedback_v46.py": "286a57db00019ba0d2348fa2b42f5fd893f11192",
    ".github/workflows/mentra-v46-feedback-preflight.yml": "0cae28f2c2614098699f5efc6e5f19c9f9b30953",
    "mentra/model.py": "ccd3fa1e626a4438bfa4b4417a3b61a0608731ed",
    "mentra/native_lora_factors.py": "c925c7f6c1eaaf6111822c2f9332a5f117693fab",
}


def git_blob_sha(data: bytes) -> str:
    """Hash bytes as a Git blob without requiring Git or contacting GitHub."""
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def verify_locks(root: Path) -> dict[str, str]:
    observed = {}
    for relative_path, expected in LOCKED_BLOBS.items():
        observed_sha = git_blob_sha((root / relative_path).read_bytes())
        observed[relative_path] = observed_sha
        if observed_sha != expected:
            raise RuntimeError(f"LOCK_MISMATCH: {relative_path} expected {expected}, got {observed_sha}")
    return observed


def validate_development_data() -> dict:
    from mentra.native_verifier_feedback_v46 import (
        DEV_SEEDS, HELDOUT_STATES, action_triplets, examples, state,
        validate_feedback, verifier_pairs,
    )
    seed = DEV_SEEDS[0]
    train, val, test = (examples(seed, part) for part in ("train", "val", "test"))
    groups = [{(r.agent, r.patient) for r in rows} for rows in (train, val, test)]
    if not (groups[0].isdisjoint(groups[1]) and groups[0].isdisjoint(groups[2])
            and groups[1].isdisjoint(groups[2])):
        raise AssertionError("NOUN_PAIR_CROSS_SPLIT_LEAKAGE")
    if [len(train), len(val), len(test)] != [256, 96, 128]:
        raise AssertionError("SPLIT_SIZE_MISMATCH")
    triples = action_triplets(seed, train)
    pairs = verifier_pairs(seed, train)
    feedback_counts = validate_feedback(pairs, train)
    if len(triples) != 512 or len(pairs) != 512 or set(feedback_counts.values()) != {64}:
        raise AssertionError("INTERVENTION_OR_VERIFIER_BALANCE_FAILED")
    def bits(tokens):
        return (int(tokens[1] == 3), (tokens[3] - 24) % 2,
                int(tokens[5] == 5), int(tokens[6] == 7))
    if any(bits(seq) in HELDOUT_STATES for t in triples for seq in t[:3]):
        raise AssertionError("HELDOUT_STATE_IN_INTERVENTION")
    if any(bits(seq) in HELDOUT_STATES for p in pairs for seq in p[:2]):
        raise AssertionError("HELDOUT_STATE_IN_VERIFIER")
    if not any(state(row) in HELDOUT_STATES for row in test):
        raise AssertionError("MISSING_HELDOUT_EVALUATION_CASES")
    return {"development_seed": seed, "split_sizes": [256, 96, 128],
            "intervention_count": len(triples), "verifier_count": len(pairs),
            "feedback_per_factor_and_label": 64,
            "heldout_factor_state_test_rows": sum(state(r) in HELDOUT_STATES for r in test),
            "no_heldout_state_in_training_feedback": True}


def run_preflight(root: Path) -> dict:
    report = {"purpose": "V46_NATIVE_DEVELOPMENT_PREFLIGHT_ONLY",
              "fresh_seed_execution": False, "preregistration_verdict": "UNCHANGED",
              "python": platform.python_version(), "checks": {}, "status": "FAIL"}
    report["checks"]["committed_blob_locks"] = verify_locks(root)
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests",
           "-p", "test_native_verifier_feedback_v46.py", "-v"]
    test = subprocess.run(cmd, cwd=root, text=True, capture_output=True, timeout=240, check=False)
    report["checks"]["real_repo_tests"] = {
        "command": cmd, "exit_code": test.returncode,
        "output": (test.stdout + "\n" + test.stderr)[-20000:]}
    if test.returncode:
        raise RuntimeError("NATIVE_IMPORT_OR_FOCUSED_TESTS_FAILED")
    report["checks"]["development_data"] = validate_development_data()
    import torch
    from mentra.native_verifier_feedback_v46 import ARMS, DEV_SEEDS, study_seed
    start = time.process_time()
    outcome = study_seed(DEV_SEEDS[0], source_steps=2, factor_steps=2, arms=ARMS)
    report["checks"]["native_2_step_smoke"] = {
        "seed": DEV_SEEDS[0], "source_steps": 2, "factor_steps": 2,
        "arms": list(outcome["runs"]), "source_qualified_at_2_steps": outcome["source_qualified"],
        "source_digest_unchanged": outcome["source_digest_unchanged"],
        "route_digest_unchanged": outcome["old_route_digest_unchanged"],
        "non_affine_control_refused": outcome["non_affine_control_refused"],
        "cpu_process_seconds": time.process_time() - start, "torch": torch.__version__}
    if set(outcome["runs"]) != set(ARMS) or len(ARMS) != 6:
        raise AssertionError("MISSING_EXPERIMENT_ARM")
    if not (outcome["source_digest_unchanged"] and outcome["old_route_digest_unchanged"]
            and outcome["non_affine_control_refused"]):
        raise AssertionError("FAILED_RETENTION_OR_NON_AFFINE_GATE")
    for name, arm in outcome["runs"].items():
        cost = arm["factor_cost"]
        if len(arm["stages"]) != 6 or cost["steps"] != 2 or cost["action_presentations"] != 128:
            raise AssertionError(f"BAD_STAGE_OR_COST: {name}")
        if cost["distinct_teacher_equivalence_labels_available"] != 512:
            raise AssertionError(f"BAD_TEACHER_BUDGET: {name}")
        expected_used = 0 if name.endswith("action_only") else 512
        if cost["distinct_teacher_equivalence_labels_used"] != expected_used:
            raise AssertionError(f"BAD_FEEDBACK_USAGE: {name}")
        if not arm["frozen_base_intact"] or arm["old_labels_replayed"]:
            raise AssertionError(f"FROZEN_BASE_OR_REPLAY_FAILURE: {name}")
    report["status"] = "PASS_DEVELOPMENT_INTEGRATION_ONLY"
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/v46_native_preflight_local.json")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    try:
        result = run_preflight(ROOT)
        status = 0
    except BaseException as exc:
        result = {"purpose": "V46_NATIVE_DEVELOPMENT_PREFLIGHT_ONLY", "status": "FAIL",
                  "fresh_seed_execution": False, "exception": str(exc),
                  "traceback": traceback.format_exc(), "python": platform.python_version()}
        status = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "evidence": str(output),
                      "fresh_seed_execution": False}, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
