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
REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_CONDITION_SEED = run_condition_seed                # injectable for tests; default = unmodified harness
_SEQUENTIAL_PAIRED_REPORT = sequential_paired_report    # injectable for tests; default = unmodified report
_ACCEPTED = accepted                                    # injectable for tests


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
            negative_controls: int, negative_controls_flat: bool, not_compute_only: bool,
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
    if any(type(b) is not bool for b in (negative_controls_flat, not_compute_only)):
        raise ValueError("negative_controls_flat and not_compute_only must be explicit booleans")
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
              "leakage_clear": leakage_clear, "negative_controls_flat": negative_controls_flat,
              "not_compute_only": not_compute_only, "sampling": "rows", "optimizer": "AdamW",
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

        report = sequential_paired_report_fn(evidences=evidences, base_checkpoint_sha256=base_checkpoint_sha256,
                                             tokenizer_sha256=tokenizer_sha, token_budget=token_budget, steps=steps,
                                             length=length, leakage_clear=leakage_clear,
                                             negative_controls_flat=negative_controls_flat,
                                             not_compute_only=not_compute_only)
        if _snapshot(checkpoint, accepted_json) != before or weights_digest(base) != base_weights_sha256:
            raise RuntimeError("protected artifacts changed; refusing completion")

        raw = [e.as_dict() if hasattr(e, "as_dict") else e for e in evidences]
        evidence_sha = _write_new(out_dir / EVIDENCE_NAME,
                                  {"schema": SCHEMA, "research_only": RESEARCH_ONLY, "raw_per_condition_seed": raw})
        report_sha = _write_new(out_dir / REPORT_NAME, report)
        total_supervised = sum(pair_totals)
        per_condition_seed = {f"{c}/{s}": t for (c, s), t in zip(ordered_pairs, pair_totals)}
        manifest = {"schema": SCHEMA, "status": "research_only_not_accepted", "complete": True,
                    "scientifically_accepted": SCIENTIFICALLY_ACCEPTED, "research_only": RESEARCH_ONLY,
                    "exploratory_only": EXPLORATORY_ONLY, "experiment_executed": True, "run_id": run_id,
                    "output_dir": str(out_dir), "configuration": config, "protocol_report_status": report.get("status"),
                    "classification": report.get("classification"), "learned_composition": report.get("learned_composition"),
                    "supervised_tokens": {"per_pair": pair_totals[0], "total": total_supervised,
                                          "per_condition_seed": per_condition_seed,
                                          "comparable_totals_across_conditions": True, "measured_not_nominal": True},
                    "runtime": {"total_seconds": runtime_total, "per_pair": per_pair_runtime,
                                "note": "wall-clock; not reproducible"},
                    "output_hashes": {EVIDENCE_NAME: evidence_sha, REPORT_NAME: report_sha},
                    "protected_unchanged": protected_unchanged, "accepted_artifacts_modified": False, "sealed_access": False,
                    "provenance": {"repo_head": _repo_head(), "python": platform.python_version(),
                                   "platform": platform.platform(), "torch": torch.__version__,
                                   "torch_num_threads": torch.get_num_threads(),
                                   "torch_cuda_available": torch.cuda.is_available(), "deterministic_dropout": 0.0,
                                   "schema_report": report.get("schema")}}
        manifest_sha = _write_new(out_dir / MANIFEST_NAME, manifest)
        manifest["output_hashes"][MANIFEST_NAME] = manifest_sha  # returned; file holds evidence+report hashes
        return manifest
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
    p.add_argument("--negative-controls-flat", action="store_true", help="explicit protocol gate assertion")
    p.add_argument("--not-compute-only", action="store_true", help="explicit protocol gate assertion")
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
