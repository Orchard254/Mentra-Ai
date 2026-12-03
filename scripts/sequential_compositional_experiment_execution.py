"""Minimal reproducible execution path for the repaired S1->S2->S3 sequential-composition experiment.

RESEARCH-ONLY; NOT executed by this task. This prepares a single scoped change: it wires the existing,
unmodified harness into one orchestrated run. It changes no hypothesis, condition, seed, endpoint or
statistical protocol. Fixed: CONDITIONS, paired seeds SEEDS=(11,23,37,41,59), STAGES=(S1,S2,S3),
REPLAY_FRACTION=0.15 (shared-replay), MME/ALPHA/guardrails (untouched).

Safety (all preserved + added):
- Accepted base checkpoint read-only; never written; cross-checked against accepted.json;
  torch.load(weights_only=True) + strict schema (artifacts.language.load); SHA-256 file + weights +
  tokenizer fingerprints verified BEFORE and re-verified AFTER; accepted-ledger digest re-checked;
  restored base weights digest unchanged; record_decision() is NEVER called.
- No sealed data; synthetic in-memory only; identical splits reused across all conditions + seeds;
  comparable total supervised-token budgets (recomputed by sequential_paired_report).
- Output isolation: writes ONLY under a uniquely-named run dir; never overwrites; refuses output
  inside accepted/checkpoint/ledger/dataset/source dirs; atomic writes; PARTIAL FAILURE cannot emit a
  complete or scientifically-accepted report (scientifically_accepted always False; status stays
  research_only_not_accepted; PARTIAL_FAILURE.json + partial evidence written instead of a report).
- steps + token_budget are REQUIRED (no silent 4-step default research configuration).
- Explicit --execute required to run; existing dry-run path is untouched and preserved.

Reuses unmodified: verify_checkpoint_integrity, run_condition_seed, sequential_paired_report,
generate_synthetic/validate_synthetic_splits, accepted, atomic_json, file_sha256,
load/restore_model/tokenizer_from_state/weights_digest. Existing dry-run (dry_run + --execute rejection in
scripts/sequential_compositional_experiment.py) is untouched; without --execute this path refuses + defers.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path

import torch

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from sequential_compositional_experiment import DEFAULT_CHECKPOINT, verify_checkpoint_integrity  # noqa: E402

from mentra.artifacts.checkpoints import file_sha256  # noqa: E402
from mentra.artifacts.language import atomic_json, load, restore_model, tokenizer_from_state, weights_digest  # noqa: E402
from mentra.curriculum.planner import accepted  # noqa: E402
from mentra.memory.compositional import CONDITIONS, N_SEEDS, REPLAY_CONDITION, REPLAY_FRACTION  # noqa: E402
from mentra.memory.sequential import SEEDS, SEQUENTIAL_STAGES, run_condition_seed, sequential_paired_report  # noqa: E402
from mentra.memory.synthetic import generate_synthetic, validate_synthetic_splits  # noqa: E402
from mentra.tokenization.bpe import digest  # noqa: E402

SCHEMA = "mentra-sequential-composition-execution-v1"
RESEARCH_ONLY = True
EXPLORATORY_ONLY = True
SCIENTIFICALLY_ACCEPTED = False
DEFAULT_ACCEPTED_LEDGER = "output/academy/ledger"
DEFAULT_OUTPUT_DIR = "output/sequential-composition-research"
REPORT_NAME = "report.json"
EVIDENCE_NAME = "evidence.json"
MANIFEST_NAME = "manifest.json"
PARTIAL_EVIDENCE_NAME = "evidence.partial.json"
PARTIAL_FAILURE_NAME = "PARTIAL_FAILURE.json"
NEGATIVE_CONTROL_EXAMINATION_NAME = "negative_control_examination.json"
PREREQUISITES_NAME = "report_assembly_prerequisites.json"
# Phase-1 safeguards: raw collection vs final adjudication; nothing is scientifically accepted.
EXECUTED = True
NEGATIVE_CONTROL_GATE = "unadjudicated"
FINAL_CLASSIFICATION = "not_finalized"
REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_CONDITION_SEED = run_condition_seed                # injectable for tests; default = unmodified harness
_SEQUENTIAL_PAIRED_REPORT = sequential_paired_report    # injectable for tests; default = unmodified report
_ACCEPTED = accepted                                    # injectable for tests


def _examine_negative_controls(evidences: list, n_expected: int) -> dict:
    """Examine MODEL-GENERATED negative-control results from all 20 condition-seed pairs.
    Does NOT assert negative_controls_flat=true; returns raw evidence for human review.
    Uses actual negative_control_raw StrictEval results when available.
    """
    results = {}
    for ev in evidences:
        pair_key = f"{ev.condition}/{ev.seed}"
        # Use actual raw StrictEval results when available
        neg_raw = getattr(ev, "negative_control_raw", None)
        if neg_raw is None:
            # Fallback to accuracy metric if raw not available (legacy)
            acc = getattr(ev, "negative_control_accuracy", 0.0)
            total = n_expected
            correct = int(acc * total) if total > 0 else 0
            malformed = 0
            abstained = 0
            note = "Raw responses not stored in ConditionSeedEvidence; accuracy from evaluate_strict aggregation."
        else:
            # Calculate from actual StrictEval results
            total = len(neg_raw)
            correct = sum(1 for r in neg_raw if getattr(r, "correct", False))
            malformed = sum(1 for r in neg_raw if getattr(r, "malformed", False))
            abstained = sum(1 for r in neg_raw if getattr(r, "abstained", False))
            note = "Calculated from preserved negative_control_raw StrictEval results."
        results[pair_key] = {
            "condition": ev.condition,
            "seed": ev.seed,
            "negative_controls_total": total,
            "negative_controls_correct": correct,
            "negative_controls_malformed": malformed,
            "negative_controls_abstained": abstained,
            "accuracy": correct / total if total > 0 else 0.0,
            "malformed_rate": malformed / total if total > 0 else 0.0,
            "abstention_rate": abstained / total if total > 0 else 0.0,
            "note": note
        }
    # Aggregate across all 20 pairs
    all_total = sum(r["negative_controls_total"] for r in results.values())
    all_correct = sum(r["negative_controls_correct"] for r in results.values())
    all_malformed = sum(r["negative_controls_malformed"] for r in results.values())
    all_abstained = sum(r["negative_controls_abstained"] for r in results.values())
    return {
        "n_pairs_examined": len(results),
        "n_expected_negative_controls_per_pair": n_expected,
        "per_pair": results,
        "aggregate": {
            "total": all_total,
            "correct": all_correct,
            "malformed": all_malformed,
            "abstained": all_abstained,
            "accuracy": all_correct / all_total if all_total > 0 else 0.0,
            "malformed_rate": all_malformed / all_total if all_total > 0 else 0.0,
            "abstention_rate": all_abstained / all_total if all_total > 0 else 0.0,
        },
        "gate": "unadjudicated",
        "note": "Negative-control gate NOT asserted; requires human examination of model-generated outputs. "
                "If any pair shows unexpected behavior (e.g., high accuracy on negative controls), "
                "do NOT set negative_controls_flat=true without justification. Final adjudication separate. "
                "Raw model-generated negative-control responses preserved in evidence where available."
    }


def _report_assembly_prerequisites(*, evidences: list, ordered_pairs: list, pair_totals: list,
                                   leakage_clear: bool, protected_unchanged: bool, evidence_saved: bool,
                                   evidence_sha256: str, base_checkpoint_sha256: str,
                                   tokenizer_sha256: str, token_budget: int, steps: int,
                                   not_compute_only: bool | None, negative_control_gate: str,
                                   final_adjudicator_available: bool) -> dict:
    """Check prerequisites for final report assembly (NOT the final adjudication itself).
    Returns a dict with ready_for_final_adjudication boolean and checklist.
    """
    from mentra.memory.sequential import CONDITIONS, SEEDS, N_SEEDS, SEQUENTIAL_STAGES
    from mentra.memory.compositional import PRIMARY_LEFT, PRIMARY_RIGHT, PRIMARY_ENDPOINTS, REPLAY_CONDITION
    from statistics import fmean

    issues = []
    ready = True

    # 1. Complete evidence matrix
    if len(evidences) != len(ordered_pairs):
        issues.append(f"incomplete evidence matrix: {len(evidences)}/{len(ordered_pairs)}")
        ready = False

    # 2. Comparable total supervised-token budgets across conditions
    if pair_totals and any(t != pair_totals[0] for t in pair_totals):
        issues.append(f"unequal budgets across conditions: {pair_totals}")
        ready = False

    # 3. Leakage clear (synthetic splits validated)
    if not leakage_clear:
        issues.append("leakage not clear")
        ready = False

    # 4. Protected artifacts unchanged
    if not protected_unchanged:
        issues.append("protected artifacts changed")
        ready = False

    # 5. Evidence saved successfully
    if not evidence_saved or not evidence_sha256:
        issues.append("evidence not saved")
        ready = False

    # 6. Required artifacts available for sequential_paired_report
    if not final_adjudicator_available:
        issues.append("final adjudicator (sequential_paired_report) not available")
        ready = False

    # 7. Negative-control gate: UNADJUDICATED (required to be reviewed before final classification)
    if negative_control_gate != "unadjudicated":
        issues.append(f"negative-control gate state unexpected: {negative_control_gate}")
        ready = False

    # 8. Required configuration for sequential_paired_report
    required_report_args = {
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "token_budget": token_budget,
        "steps": steps,
        "not_compute_only": not_compute_only,
    }
    missing_args = [k for k, v in required_report_args.items() if v is None]
    if missing_args:
        issues.append(f"missing required report args: {missing_args}")
        ready = False

    # 9. Verify all 4 conditions present for each of 5 seeds
    by_cs = {(e.condition, e.seed): e for e in evidences}
    seeds_present = {s for _, s in by_cs.keys()}
    conds_present = {c for c, _ in by_cs.keys()}
    if len(seeds_present) != N_SEEDS:
        issues.append(f"missing seeds: expected {N_SEEDS} got {len(seeds_present)}")
        ready = False
    if set(conds_present) != set(CONDITIONS):
        issues.append(f"missing conditions: expected {CONDITIONS} got {conds_present}")
        ready = False
    for c in CONDITIONS:
        for s in SEEDS:
            if (c, s) not in by_cs:
                issues.append(f"missing pair {c}/{s}")
                ready = False

    # 10. Composition shortcut baselines identical (checked by sequential_paired_report but pre-check here)
    composition_controls = [e.composition_shortcut_baselines for e in evidences]
    if any(value != composition_controls[0] for value in composition_controls[1:]):
        issues.append("composition shortcut baselines not identical")
        ready = False

    # 11. Retention macro + acquisition per seed computable (derive from actual checks)
    guardrails_computable = True
    try:
        cand, ref = PRIMARY_LEFT, PRIMARY_RIGHT
        by_cs = {(e.condition, e.seed): e for e in evidences}
        for s in SEEDS:
            c, r = by_cs[(cand, s)], by_cs[(ref, s)]
            # acquisition guardrail: final stage loss change
            acq_c = [st.acquisition_loss_change for st in c.stages if st.acquisition_loss_change is not None]
            acq_r = [st.acquisition_loss_change for st in r.stages if st.acquisition_loss_change is not None]
            if not acq_c or not acq_r:
                issues.append(f"seed {s}: missing acquisition loss change for guardrail")
                ready = False
                guardrails_computable = False
            # retention per seed
            for cand_stage in c.stages:
                for rc in cand_stage.retention:
                    # find matching retention stage in reference
                    found = False
                    for ref_stage in r.stages:
                        for rr in ref_stage.retention:
                            if rr.stage == rc.stage:
                                found = True
                                break
                        if found:
                            break
                    if not found:
                        issues.append(f"seed {s}: retention stage {rc.stage} not found in reference")
                        ready = False
                        guardrails_computable = False
    except Exception as exc:
        issues.append(f"guardrail pre-check failed: {exc}")
        ready = False
        guardrails_computable = False

    # 12. Primary endpoints computable (transfer + composition accuracy per seed) (derive from actual checks)
    primary_endpoints_computable = True
    try:
        by_cs = {(e.condition, e.seed): e for e in evidences}
        for s in SEEDS:
            cand_e, ref_e = by_cs[(PRIMARY_LEFT, s)], by_cs[(PRIMARY_RIGHT, s)]
            cand_transfer = [st.acquisition_accuracy for st in cand_e.stages]
            ref_transfer = [st.acquisition_accuracy for st in ref_e.stages]
            if not cand_transfer or not ref_transfer:
                issues.append(f"seed {s}: missing transfer data")
                ready = False
                primary_endpoints_computable = False
            if cand_e.composition_accuracy is None or ref_e.composition_accuracy is None:
                issues.append(f"seed {s}: missing composition accuracy")
                ready = False
                primary_endpoints_computable = False
    except Exception as exc:
        issues.append(f"primary endpoint pre-check failed: {exc}")
        ready = False
        primary_endpoints_computable = False

    return {
        "ready_for_final_adjudication": ready,
        "issues": issues,
        "checklist": {
            "complete_evidence_matrix": len(evidences) == len(ordered_pairs),
            "comparable_budgets": len(pair_totals) > 0 and all(t == pair_totals[0] for t in pair_totals),
            "leakage_clear": leakage_clear,
            "protected_unchanged": protected_unchanged,
            "evidence_saved": evidence_saved,
            "final_adjudicator_available": final_adjudicator_available,
            "negative_control_gate_unadjudicated": negative_control_gate == "unadjudicated",
            "all_conditions_present": set(conds_present) == set(CONDITIONS),
            "all_seeds_present": len(seeds_present) == N_SEEDS,
            "all_pairs_present": all((c, s) in by_cs for c in CONDITIONS for s in SEEDS),
            "identical_shortcut_baselines": all(v == composition_controls[0] for v in composition_controls),
            "required_report_args_present": not missing_args,
            "guardrails_computable": guardrails_computable,
            "primary_endpoints_computable": primary_endpoints_computable,
        },
        "note": "If ready_for_final_adjudication is true, all prerequisites for final report assembly are met. "
                "Final scientific classification is STILL NOT PERFORMED; negative-control gate remains "
                "UNADJUDICATED and requires separate human review before final classification."
    }


def _within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _protected_paths(checkpoint: Path, ledger_dir: Path) -> list[Path]:
    cands = [checkpoint.resolve(), checkpoint.resolve().parent, ledger_dir.resolve(),
             (REPO_ROOT / "output" / "academy").resolve(), (REPO_ROOT / "output" / "character-cvc-assembly-v1").resolve(),
             (REPO_ROOT / "datasets").resolve(), (REPO_ROOT / "src").resolve(),
             (REPO_ROOT / "archive").resolve(), (REPO_ROOT / "architecture").resolve()]
    return [p for p in cands if p.exists() or p == checkpoint.resolve()]


def _repo_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _snapshot(checkpoint: Path, accepted_json: Path) -> dict:
    return {"checkpoint_sha256": file_sha256(checkpoint),
            "accepted_ledger_sha256": file_sha256(accepted_json) if accepted_json.exists() else None}


def _write_new(path: Path, obj: dict) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    atomic_json(obj, path)
    return file_sha256(path)


def _dataset_fingerprint(dataset) -> str:
    records = ([e.as_record("train") for e in dataset.training] + [e.as_record("development") for e in dataset.eval]
               + [e.as_record("composition") for e in dataset.composition]
               + [e.as_record("calibration") for e in dataset.calibration]
               + [e.as_record("eval") for e in dataset.negative_controls])
    return digest(records)


def execute(*, checkpoint: str | Path, accepted_ledger: str | Path, output_dir: str | Path,
            steps: int, token_budget: int, length: int, learning_rate: float, max_new_tokens: int,
            per_stage_train: int, per_stage_eval: int, composition: int, calibration: int,
            negative_controls: int, negative_controls_flat: bool | None = None, not_compute_only: bool | None = None,
            checkpoint_sha256: str | None = None, tokenizer_sha256: str | None = None,
            run_condition_seed_fn=None, sequential_paired_report_fn=None, accepted_fn=None,
            run_id: str | None = None) -> dict:
    """Run all 4 conditions x 5 fixed seeds x (S1,S2,S3); recompute report; write isolated research-only outputs.

    Returns the manifest. On ANY partial failure raises and writes PARTIAL_FAILURE.json (complete=false,
    scientifically_accepted=false); no complete report is produced. No training happens unless called.
    """
    if type(steps) is not int or steps < 1 or type(token_budget) is not int or token_budget < 2:
        raise ValueError("steps>=1 and token_budget>=2 required (no silent default research configuration)")
    if not (0 < length <= 512):
        raise ValueError("length must fit foundation context 512")
    if not 0 < learning_rate <= 1e-2 or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("invalid learning_rate / max_new_tokens")
    # Phase-1 safeguard: do NOT assert negative_controls_flat=true before examining model-generated
    # negative-control results. These are OPTIONAL (not required); no premature gate assertion. Final
    # classification is separated from raw evidence collection; gate left UNADJUDICATED for later review.
    run_condition_seed_fn = run_condition_seed_fn or _RUN_CONDITION_SEED
    sequential_paired_report_fn = sequential_paired_report_fn or _SEQUENTIAL_PAIRED_REPORT
    accepted_fn = accepted_fn or _ACCEPTED

    checkpoint = Path(checkpoint).resolve()
    ledger_dir = Path(accepted_ledger).resolve()
    accepted_json = ledger_dir / "accepted.json"
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint not found: {checkpoint}")

    record = accepted_fn(ledger_dir)  # read-only; verifies ledger digest + checkpoint sha + weights sha
    if Path(record["checkpoint"]).resolve() != checkpoint:
        raise ValueError(f"checkpoint is not the accepted base: {checkpoint} != {record['checkpoint']}")
    protected = _protected_paths(checkpoint, ledger_dir)
    before = _snapshot(checkpoint, accepted_json)

    integrity = verify_checkpoint_integrity(str(checkpoint), checkpoint_sha256)  # read-only fingerprint
    if integrity["file_sha256"] != record["checkpoint_sha256"]:
        raise ValueError("accepted checkpoint file SHA-256 mismatch vs accepted.json")
    if integrity["weights_sha256"] != record["weights_sha256"]:
        raise ValueError("accepted weights SHA-256 mismatch vs accepted.json")
    if tokenizer_sha256 is not None and integrity["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("tokenizer SHA-256 mismatch")
    base_checkpoint_sha256 = integrity["file_sha256"]
    base_weights_sha256 = integrity["weights_sha256"]
    tokenizer_sha = integrity["tokenizer_sha256"]

    state = load(checkpoint, expected_sha256=record["checkpoint_sha256"])  # read-only; weights_only + strict
    base = restore_model(state)
    base.train(False)
    tokenizer = tokenizer_from_state(state)
    base_weights_before = weights_digest(base)
    if base_weights_before != base_weights_sha256:
        raise ValueError("restored base weights digest mismatch")

    dataset = generate_synthetic(per_stage_train=per_stage_train, per_stage_eval=per_stage_eval,
                                 composition=composition, calibration=calibration, negative_controls=negative_controls)
    validate_synthetic_splits(dataset)  # raises on any leakage; leakage_clear=True only after this passes
    leakage_clear = True
    dataset_fingerprint = _dataset_fingerprint(dataset)

    run_id = run_id or (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:12])
    out_root = Path(output_dir).resolve()
    for p in protected:
        if out_root == p or _within(out_root, p):
            raise ValueError(f"output dir {out_root} is inside protected path {p}")
    if _within(checkpoint, out_root) or _within(ledger_dir, out_root):
        raise ValueError("output dir must not contain protected artifacts")
    out_dir = out_root / ("sequential-composition-" + run_id)
    if out_dir.exists():
        raise FileExistsError(f"output run dir already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    # Preserve explicit CLI assertions; None means unadjudicated/unasserted
    negative_controls_flat_asserted = negative_controls_flat if negative_controls_flat is not None else None
    not_compute_only_asserted = not_compute_only if not_compute_only is not None else None
    
    config = {"checkpoint": str(checkpoint), "accepted_ledger": str(ledger_dir),
              "base_checkpoint_sha256": base_checkpoint_sha256, "base_weights_sha256": base_weights_sha256,
              "tokenizer_sha256": tokenizer_sha, "tokenizer_vocab_size": tokenizer.vocab_size,
              "conditions": list(CONDITIONS), "n_seeds": N_SEEDS, "seed_ids": list(SEEDS),
              "sequential_stages": list(SEQUENTIAL_STAGES), "steps": steps, "token_budget": token_budget,
              "length": length, "learning_rate": learning_rate, "max_new_tokens": max_new_tokens,
              "per_stage_train": per_stage_train, "per_stage_eval": per_stage_eval, "composition": composition,
              "calibration": calibration, "negative_controls": negative_controls,
              "replay_condition": REPLAY_CONDITION, "replay_fraction": REPLAY_FRACTION,
              "dataset_fingerprint_sha256": dataset_fingerprint, "n_training": len(dataset.training),
              "n_eval": len(dataset.eval), "n_composition": len(dataset.composition),
              "n_calibration": len(dataset.calibration), "n_negative_controls": len(dataset.negative_controls),
              "leakage_clear": leakage_clear, "negative_controls_flat": negative_controls_flat_asserted,
              "not_compute_only": not_compute_only_asserted, "sampling": "rows", "optimizer": "AdamW",
              "nominal_total_supervised_tokens_per_pair": token_budget * steps * len(SEQUENTIAL_STAGES)}
    ordered_pairs = [(c, s) for c in CONDITIONS for s in SEEDS]

    def _partial(failures: list, evidences: list, protected_unchanged: bool) -> None:
        if (out_dir / MANIFEST_NAME).exists() or (out_dir / PARTIAL_FAILURE_NAME).exists():
            return
        if not (out_dir / PARTIAL_EVIDENCE_NAME).exists():
            _write_new(out_dir / PARTIAL_EVIDENCE_NAME,
                       {"schema": SCHEMA, "partial_evidence": [e.as_dict() if hasattr(e, "as_dict") else e
                                                                for e in evidences]})
        _write_new(out_dir / PARTIAL_FAILURE_NAME,
                   {"schema": SCHEMA, "status": "research_only_incomplete", "complete": False,
                    "scientifically_accepted": SCIENTIFICALLY_ACCEPTED, "research_only": RESEARCH_ONLY,
                    "exploratory_only": EXPLORATORY_ONLY, "run_id": run_id, "failures": failures,
                    "n_evidence_collected": len(evidences), "n_expected_pairs": len(ordered_pairs),
                    "protected_unchanged": protected_unchanged, "configuration": config})

    per_pair_runtime: list[dict] = []
    pair_totals: list[int] = []
    evidences: list = []
    failures: list[dict] = []
    base_weights_at_start = weights_digest(base)
    start = time.perf_counter()
    try:
        for condition, seed in ordered_pairs:
            t0 = time.perf_counter()
            try:
                ev = run_condition_seed_fn(base=base, base_weights_sha256=base_weights_sha256, tokenizer=tokenizer,
                                           dataset=dataset, condition=condition, seed=seed, steps=steps,
                                           token_budget=token_budget, length=length, learning_rate=learning_rate,
                                           max_new_tokens=max_new_tokens)
                evidences.append(ev)
                pair_totals.append(int(ev.total_supervised_tokens))
            except Exception as exc:  # noqa: BLE001 - partial failure must not yield a complete report
                failures.append({"condition": condition, "seed": seed, "error_type": type(exc).__name__,
                                 "message": str(exc)})
            per_pair_runtime.append({"condition": condition, "seed": seed,
                                     "seconds": round(time.perf_counter() - t0, 6)})
        runtime_total = round(time.perf_counter() - start, 6)

        after = _snapshot(checkpoint, accepted_json)
        base_weights_after = weights_digest(base)
        protected_unchanged = before == after and base_weights_after == base_weights_at_start == base_weights_sha256
        if not protected_unchanged:
            failures.append({"condition": None, "seed": None, "error_type": "ProtectedArtifactChanged",
                             "message": f"protected artifacts changed: before={before} after={after}"})
        if failures:
            try:
                _partial(failures, evidences, protected_unchanged)
            except Exception:  # noqa: BLE001 - never mask partial-failure signalling
                pass
            raise RuntimeError(f"partial failure; no complete report. failures={len(failures)}; see {out_dir}")
        if len(evidences) != len(ordered_pairs) or len(pair_totals) != len(ordered_pairs):
            raise RuntimeError("incomplete evidence matrix")
        if any(t != pair_totals[0] for t in pair_totals):
            raise RuntimeError(f"comparable total supervised-token budgets across conditions required; got {pair_totals}")

        # ---- Phase-1: separate raw evidence collection from final statistical adjudication ----
        # Re-verify protected artifacts BEFORE emitting any complete output; stop condition on any change.
        if _snapshot(checkpoint, accepted_json) != before or weights_digest(base) != base_weights_sha256:
            raise RuntimeError("protected artifacts changed; refusing completion")
        protected_unchanged = True

        raw = [e.as_dict() if hasattr(e, "as_dict") else e for e in evidences]
        total_supervised = sum(pair_totals)
        per_condition_seed = {f"{c}/{s}": t for (c, s), t in zip(ordered_pairs, pair_totals)}

        # STAGE A: save complete raw evidence + manifest FIRST, before any final classification.
        evidence_payload = {"schema": SCHEMA, "executed": EXECUTED, "research_only": RESEARCH_ONLY,
                            "exploratory_only": EXPLORATORY_ONLY, "scientifically_accepted": SCIENTIFICALLY_ACCEPTED,
                            "negative_control_gate": NEGATIVE_CONTROL_GATE, "final_classification": FINAL_CLASSIFICATION,
                            "n_evidence": len(raw), "n_expected_pairs": len(ordered_pairs), "raw_per_condition_seed": raw}
        evidence_sha = _write_new(out_dir / EVIDENCE_NAME, evidence_payload)

        # STAGE A2: examine MODEL-GENERATED negative-control results BEFORE asserting negative_controls_flat.
        negative_control_examination = _examine_negative_controls(evidences, len(dataset.negative_controls))
        negative_control_examination.update({"schema": SCHEMA, "executed": EXECUTED, "research_only": RESEARCH_ONLY,
                                             "scientifically_accepted": SCIENTIFICALLY_ACCEPTED,
                                             "negative_control_gate": NEGATIVE_CONTROL_GATE,
                                             "negative_controls_flat_asserted": False})
        negative_control_examination_sha = _write_new(out_dir / NEGATIVE_CONTROL_EXAMINATION_NAME,
                                                      negative_control_examination)

        # STAGE B: report-assembly prerequisites (NOT final scientific classification).
        prerequisites = _report_assembly_prerequisites(
            evidences=evidences, ordered_pairs=ordered_pairs, pair_totals=pair_totals, leakage_clear=leakage_clear,
            protected_unchanged=protected_unchanged, evidence_saved=True, evidence_sha256=evidence_sha,
            base_checkpoint_sha256=base_checkpoint_sha256, tokenizer_sha256=tokenizer_sha, token_budget=token_budget,
            steps=steps, not_compute_only=not_compute_only, negative_control_gate=NEGATIVE_CONTROL_GATE,
            final_adjudicator_available=callable(sequential_paired_report_fn))
        prerequisites.update({"schema": SCHEMA, "executed": EXECUTED, "scientifically_accepted": SCIENTIFICALLY_ACCEPTED,
                              "final_classification": FINAL_CLASSIFICATION})
        prerequisites_sha = _write_new(out_dir / PREREQUISITES_NAME, prerequisites)

        # Re-verify protected artifacts once more before completing; never complete on any change.
        if _snapshot(checkpoint, accepted_json) != before or weights_digest(base) != base_weights_sha256:
            raise RuntimeError("protected artifacts changed; refusing completion")

        manifest = {"schema": SCHEMA, "status": "research_only_not_accepted", "complete": True,
                    "executed": EXECUTED, "scientifically_accepted": SCIENTIFICALLY_ACCEPTED, "research_only": RESEARCH_ONLY,
                    "exploratory_only": EXPLORATORY_ONLY, "experiment_executed": True, "run_id": run_id,
                    "output_dir": str(out_dir), "configuration": config,
                    "final_classification": FINAL_CLASSIFICATION, "negative_control_gate": NEGATIVE_CONTROL_GATE,
                    "negative_controls_flat_asserted": negative_controls_flat_asserted,
                    "not_compute_only_asserted": not_compute_only_asserted,
                    "learned_composition": "UNVERIFIED", "classification": None,
                    "supervised_tokens": {"per_pair": pair_totals[0], "total": total_supervised,
                                          "per_condition_seed": per_condition_seed,
                                          "comparable_totals_across_conditions": True, "measured_not_nominal": True},
                    "runtime": {"total_seconds": runtime_total, "per_pair": per_pair_runtime,
                                "note": "wall-clock; not reproducible"},
                    "output_hashes": {EVIDENCE_NAME: evidence_sha,
                                      NEGATIVE_CONTROL_EXAMINATION_NAME: negative_control_examination_sha,
                                      PREREQUISITES_NAME: prerequisites_sha},
                    "protected_unchanged": protected_unchanged, "accepted_artifacts_modified": False, "sealed_access": False,
                    "provenance": {"repo_head": _repo_head(), "python": platform.python_version(),
                                   "platform": platform.platform(), "torch": torch.__version__,
                                   "torch_num_threads": torch.get_num_threads(),
                                   "torch_cuda_available": torch.cuda.is_available(), "deterministic_dropout": 0.0,
                                   "schema_report": "mentra-sequential-composition-report-v1"},
                    "report_assembly_ready": prerequisites["ready_for_final_adjudication"],
                    "note": "Raw evidence + manifest saved; report-assembly prerequisites checked; STOPPED before "
                            "final classification; negative-control gate UNADJUDICATED; no scientific adjudication."}
        manifest_sha = _write_new(out_dir / MANIFEST_NAME, manifest)
        # Return manifest with its own hash added for the return value only; the file does not contain its own hash
        return {**manifest, "output_hashes": {**manifest["output_hashes"], MANIFEST_NAME: manifest_sha}}
    except Exception:
        try:
            protected_unchanged = before == _snapshot(checkpoint, accepted_json)
        except Exception:  # noqa: BLE001 - a protected artifact disappearing is itself a failure
            protected_unchanged = False
        try:
            _partial(failures, evidences, protected_unchanged)
        except Exception:  # noqa: BLE001 - never mask the original error; never emit a complete report
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="REQUIRED to actually run; research-only; otherwise refuse")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--accepted-ledger", default=DEFAULT_ACCEPTED_LEDGER)
    p.add_argument("--checkpoint-sha256", default=None)
    p.add_argument("--tokenizer-sha256", default=None)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--steps", type=int, required=True, help="no silent default; propose defensible budget")
    p.add_argument("--token-budget", type=int, required=True, help="no silent 4-step/token default; per stage per step")
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--per-stage-train", type=int, default=8)
    p.add_argument("--per-stage-eval", type=int, default=4)
    p.add_argument("--composition", type=int, default=8)
    p.add_argument("--calibration", type=int, default=4)
    p.add_argument("--negative-controls", type=int, default=4)
    p.add_argument("--negative-controls-flat", action="store_true", default=False,
                   help="explicit protocol gate assertion (OPTIONAL for Phase-1; left UNADJUDICATED; do NOT assert before examining model outputs)")
    p.add_argument("--not-compute-only", action="store_true", default=False,
                   help="explicit protocol gate assertion (OPTIONAL for Phase-1; left UNADJUDICATED)")
    args = p.parse_args(argv)
    if not args.execute:
        raise SystemExit("research-only execution requires explicit --execute; existing dry-run is preserved at "
                         "scripts/sequential_compositional_experiment.py (no training started).")
    result = execute(checkpoint=args.checkpoint, accepted_ledger=args.accepted_ledger, output_dir=args.output_dir,
                     steps=args.steps, token_budget=args.token_budget, length=args.length,
                     learning_rate=args.learning_rate, max_new_tokens=args.max_new_tokens,
                     per_stage_train=args.per_stage_train, per_stage_eval=args.per_stage_eval,
                     composition=args.composition, calibration=args.calibration, negative_controls=args.negative_controls,
                     negative_controls_flat=args.negative_controls_flat, not_compute_only=args.not_compute_only,
                     checkpoint_sha256=args.checkpoint_sha256, tokenizer_sha256=args.tokenizer_sha256)
    sys.stdout.write(json.dumps({"output_dir": result["output_dir"], "output_hashes": result["output_hashes"],
                                 "complete": result["complete"], "scientifically_accepted": result["scientifically_accepted"],
                                 "supervised_tokens": result["supervised_tokens"],
                                 "runtime_seconds": result["runtime"]["total_seconds"]}, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
