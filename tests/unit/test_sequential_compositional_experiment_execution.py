"""Execution-orchestration tests for scripts/sequential_compositional_experiment_execution.py.

RESEARCH-ONLY. No real training is started: run_condition_seed is replaced with a deterministic fake;
the unmodified sequential_paired_report recomputes paired stats + guardrails. The accepted checkpoint
and accepted ledger are read-only; nothing accepted is modified. No sealed data.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import sequential_compositional_experiment_execution as exec_mod  # noqa: E402
from mentra.artifacts.checkpoints import file_sha256  # noqa: E402
from mentra.memory.compositional import CONDITIONS, N_SEEDS, REPLAY_FRACTION  # noqa: E402
from mentra.memory.sequential import (  # noqa: E402
    SEEDS,
    SEQUENTIAL_STAGES,
    ConditionSeedEvidence,
    RetentionMeasurement,
    StageRecord,
    sequential_paired_report,
)

ACCEPTED = ROOT / "output" / "character-cvc-assembly-v1" / "seed-42" / "step-00000720.pt"
LEDGER = ROOT / "output" / "academy" / "ledger"
STEPS = 2
TOKEN_BUDGET = 128
LENGTH = 512
SHORTCUTS = {"n": 8.0, "constant_same": 0.5, "constant_different": 0.5}


def _stage(name: str, acc: float, acq: float, retention: list) -> StageRecord:
    return StageRecord(name, 0.5, 0.5 + acq, acq, acc, 0.0, 0.0, [], retention, [], {})


def _evidence(condition: str, seed: int, *, total_supervised: int, weights_sha: str) -> ConditionSeedEvidence:
    acc = 0.8 if condition == "stable-adaptive" else 0.5
    acq = -0.01 if condition == "stable-adaptive" else 0.01
    stages = [
        _stage("S1", acc, acq, []),
        _stage("S2", acc, acq, [RetentionMeasurement("S1", 0.4, 0.4, 0.0)]),
        _stage("S3", acc, acq, [RetentionMeasurement("S1", 0.4, 0.4, 0.0), RetentionMeasurement("S2", 0.4, 0.4, 0.0)]),
    ]
    # Phase-1: negative_control_raw is NOT in ConditionSeedEvidence; negative_control_accuracy is the metric.
    # The negative_control_examination will use the per-pair negative_control_accuracy values.
    # We can't easily inject raw StrictEval here without modifying the dataclass, so the examination
    # will use the aggregate accuracy metric from the evidence.
    return ConditionSeedEvidence(condition, seed, stages, acc, 0.0, 0.0, [], 1.0, [], 1.0, {},
                                 total_supervised, 8192, weights_sha, weights_sha,
                                 calibration={"knownness": {"brier": 0.0, "ece": 0.0, "n": 5.0}},
                                 composition_shortcut_baselines=dict(SHORTCUTS))


def _make_fake_runner(calls: list, *, total_supervised: int, fail_on=None):
    def fake(*, base, base_weights_sha256, tokenizer, dataset, condition, seed, steps, token_budget, length,
             learning_rate, max_new_tokens):
        calls.append({"condition": condition, "seed": seed, "steps": steps, "token_budget": token_budget,
                      "length": length, "learning_rate": learning_rate, "max_new_tokens": max_new_tokens,
                      "dataset_id": id(dataset), "base_id": id(base), "base_weights_sha256": base_weights_sha256})
        if fail_on is not None and (condition, seed) == fail_on:
            raise RuntimeError("injected stage failure")
        return _evidence(condition, seed, total_supervised=total_supervised, weights_sha=base_weights_sha256)
    return fake


def _run(tmp_path, calls, *, runner, report_fn=sequential_paired_report, run_id="rid",
         negative_controls_flat=None, not_compute_only=None):
    return exec_mod.execute(checkpoint=ACCEPTED, accepted_ledger=LEDGER, output_dir=tmp_path,
                            steps=STEPS, token_budget=TOKEN_BUDGET, length=LENGTH, learning_rate=2e-4,
                            max_new_tokens=96, per_stage_train=8, per_stage_eval=4, composition=8,
                            calibration=4, negative_controls=4, 
                            negative_controls_flat=negative_controls_flat, not_compute_only=not_compute_only,
                            run_condition_seed_fn=runner, sequential_paired_report_fn=report_fn, run_id=run_id)


# ---- execution orchestration ----
def test_execution_orchestration_runs_four_conditions_x_five_seeds_x_three_stages(tmp_path):
    calls: list = []
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    manifest = _run(tmp_path, calls, runner=_make_fake_runner(calls, total_supervised=total))
    assert len(calls) == len(CONDITIONS) * N_SEEDS == 20
    assert {c["condition"] for c in calls} == set(CONDITIONS)
    assert sorted({c["seed"] for c in calls}) == list(SEEDS) == [11, 23, 37, 41, 59]
    assert {(c["condition"], c["seed"]) for c in calls} == {(c, s) for c in CONDITIONS for s in SEEDS}
    # identical budget knobs across every pair; identical dataset + base object reused
    for key in ("steps", "token_budget", "length", "learning_rate", "max_new_tokens"):
        assert len({c[key] for c in calls}) == 1, key
    assert len({c["dataset_id"] for c in calls}) == 1 and len({c["base_id"] for c in calls}) == 1
    # fixed protocol not overridable
    assert manifest["configuration"]["conditions"] == list(CONDITIONS)
    assert manifest["configuration"]["seed_ids"] == list(SEEDS)
    assert manifest["configuration"]["sequential_stages"] == list(SEQUENTIAL_STAGES)
    assert manifest["configuration"]["replay_condition"] == "shared-replay"
    assert manifest["configuration"]["replay_fraction"] == REPLAY_FRACTION == 0.15
    assert manifest["configuration"]["steps"] == STEPS and manifest["configuration"]["token_budget"] == TOKEN_BUDGET
    assert len(SEQUENTIAL_STAGES) == 3
    # supervised-token accounting: comparable totals across all 4 x 5, measured
    assert manifest["supervised_tokens"]["per_pair"] == total
    assert manifest["supervised_tokens"]["total"] == total * 20
    assert manifest["supervised_tokens"]["comparable_totals_across_conditions"] is True
    assert len(manifest["supervised_tokens"]["per_condition_seed"]) == 20
    # Phase-1: negative_control_gate is unadjudicated, final_classification not_finalized
    assert manifest["negative_control_gate"] == "unadjudicated"
    assert manifest["final_classification"] == "not_finalized"
    # When not asserted (None passed), the manifest should show None (unadjudicated)
    assert manifest["negative_controls_flat_asserted"] is None
    assert manifest["not_compute_only_asserted"] is None
    assert manifest["learned_composition"] == "UNVERIFIED"
    assert manifest["classification"] is None


def test_phase1_stops_before_final_classification_negative_control_gate_unadjudicated(tmp_path):
    calls: list = []
    captured: dict = {}
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)

    def spy_report(**kwargs):
        captured.update(kwargs)
        return sequential_paired_report(**kwargs)

    # Phase-1: sequential_paired_report is NOT called; run completes with raw evidence saved
    manifest = _run(tmp_path, calls, runner=_make_fake_runner(calls, total_supervised=total), report_fn=spy_report)
    # report_fn was NOT called in Phase-1
    assert "token_budget" not in captured or len(captured) == 0
    # Phase-1 outputs: evidence.json, negative_control_examination.json, report_assembly_prerequisites.json, manifest.json
    out_dir = Path(manifest["output_dir"])
    produced = {p.name for p in out_dir.iterdir()}
    assert "evidence.json" in produced
    assert "negative_control_examination.json" in produced
    assert "report_assembly_prerequisites.json" in produced
    assert "manifest.json" in produced
    assert "report.json" not in produced  # NOT produced in Phase-1
    # negative-control gate unadjudicated
    assert manifest["negative_control_gate"] == "unadjudicated"
    assert manifest["final_classification"] == "not_finalized"
    # When not asserted (None passed), the manifest should show None (unadjudicated)
    assert manifest["negative_controls_flat_asserted"] is None
    assert manifest["not_compute_only_asserted"] is None
    # raw evidence preserved
    evidence = (out_dir / "evidence.json").read_text()
    assert '"schema":"mentra-sequential-composition-execution-v1"' in evidence
    assert '"executed":true' in evidence
    assert '"negative_control_gate":"unadjudicated"' in evidence
    assert '"final_classification":"not_finalized"' in evidence


def test_per_stage_and_control_evidence_is_preserved_raw(tmp_path):
    calls: list = []
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    manifest = _run(tmp_path, calls, runner=_make_fake_runner(calls, total_supervised=total))
    out_dir = Path(manifest["output_dir"])
    evidence = (out_dir / "evidence.json").read_text()
    assert '"schema":"mentra-sequential-composition-execution-v1"' in evidence
    for needle in ("acquisition_loss_before", "acquisition_loss_after", "acquisition_accuracy", "retention",
                   "composition_accuracy", "unfamiliar_rejection_rate", "negative_control_accuracy", "calibration",
                   "composition_shortcut_baselines", "total_supervised_tokens", "replay_accounting"):
        assert needle in evidence, needle
    for stage in ("S1", "S2", "S3"):
        assert f'"stage":"{stage}"' in evidence
    # Phase-1: negative-control examination also saved
    nc_exam = (out_dir / "negative_control_examination.json").read_text()
    assert '"negative_control_gate":"unadjudicated"' in nc_exam
    assert '"negative_controls_flat_asserted":false' in nc_exam
    assert "aggregate" in nc_exam
    assert "per_pair" in nc_exam


# ---- reproducibility ----
def test_reproducibility_identical_evidence_and_fingerprints_no_report_in_phase1(tmp_path):
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    c1, c2 = [], []
    m1 = _run(tmp_path / "a", c1, runner=_make_fake_runner(c1, total_supervised=total), run_id="one")
    m2 = _run(tmp_path / "b", c2, runner=_make_fake_runner(c2, total_supervised=total), run_id="two")
    d1, d2 = Path(m1["output_dir"]), Path(m2["output_dir"])
    # Phase-1: evidence.json, negative_control_examination.json, report_assembly_prerequisites.json, manifest.json
    assert (d1 / "evidence.json").read_bytes() == (d2 / "evidence.json").read_bytes()
    assert (d1 / "negative_control_examination.json").read_bytes() == (d2 / "negative_control_examination.json").read_bytes()
    assert (d1 / "report_assembly_prerequisites.json").read_bytes() == (d2 / "report_assembly_prerequisites.json").read_bytes()
    assert m1["output_hashes"]["evidence.json"] == m2["output_hashes"]["evidence.json"]
    assert m1["output_hashes"]["negative_control_examination.json"] == m2["output_hashes"]["negative_control_examination.json"]
    assert m1["output_hashes"]["report_assembly_prerequisites.json"] == m2["output_hashes"]["report_assembly_prerequisites.json"]
    # output hashes are real sha256 of the written bytes
    assert m1["output_hashes"]["evidence.json"] == hashlib.sha256((d1 / "evidence.json").read_bytes()).hexdigest()
    assert m1["output_hashes"]["negative_control_examination.json"] == hashlib.sha256((d1 / "negative_control_examination.json").read_bytes()).hexdigest()
    # exact configuration + checkpoint/tokenizer fingerprints + seed ids + supervised counts recorded
    assert m1["configuration"] == m2["configuration"]
    assert len(m1["configuration"]["base_checkpoint_sha256"]) == 64 and len(m1["configuration"]["base_weights_sha256"]) == 64
    assert len(m1["configuration"]["tokenizer_sha256"]) == 64 and m1["configuration"]["tokenizer_vocab_size"] == 4096
    assert m1["configuration"]["seed_ids"] == list(SEEDS)
    assert m1["configuration"]["dataset_fingerprint_sha256"] == m2["configuration"]["dataset_fingerprint_sha256"]
    assert m1["supervised_tokens"] == m2["supervised_tokens"]
    assert "runtime" in m1 and "total_seconds" in m1["runtime"]  # runtime recorded (not reproducible)
    assert m1["provenance"]["repo_head"] and m1["provenance"]["torch"] and m1["provenance"]["python"]
    assert m1["output_dir"] != m2["output_dir"] and m1["run_id"] != m2["run_id"]  # unique naming


def test_base_checkpoint_unchanged_and_fingerprints_match_accepted(tmp_path):
    checkpoint_before = ACCEPTED.read_bytes()
    ledger_file = LEDGER / "accepted.json"
    ledger_before = ledger_file.read_bytes()
    sha_before = file_sha256(ACCEPTED)
    calls: list = []
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    manifest = _run(tmp_path, calls, runner=_make_fake_runner(calls, total_supervised=total))
    assert ACCEPTED.read_bytes() == checkpoint_before and ledger_file.read_bytes() == ledger_before
    assert file_sha256(ACCEPTED) == sha_before
    assert manifest["protected_unchanged"] is True and manifest["accepted_artifacts_modified"] is False
    assert manifest["sealed_access"] is False
    # nothing accepted produced inside output dir
    produced = {p.name for p in Path(manifest["output_dir"]).iterdir()}
    # Phase-1 outputs: evidence, negative_control_examination, report_assembly_prerequisites, manifest (no report.json)
    assert produced == {"evidence.json", "negative_control_examination.json", "report_assembly_prerequisites.json", "manifest.json"}


# ---- failure handling ----
def test_partial_failure_cannot_produce_complete_or_accepted_report(tmp_path):
    calls: list = []
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    runner = _make_fake_runner(calls, total_supervised=total, fail_on=("shared", 23))
    with pytest.raises(RuntimeError):
        _run(tmp_path, calls, runner=runner, run_id="fail")
    out_dir = tmp_path / ("sequential-composition-" + "fail")
    assert not (out_dir / "report.json").exists() and not (out_dir / "manifest.json").exists()
    partial = out_dir / "PARTIAL_FAILURE.json"
    assert partial.exists()
    import json
    payload = json.loads(partial.read_text())
    assert payload["complete"] is False and payload["scientifically_accepted"] is False
    assert payload["status"] == "research_only_incomplete" and payload["research_only"] is True
    assert payload["failures"] and payload["failures"][0]["condition"] == "shared" and payload["failures"][0]["seed"] == 23
    assert (out_dir / "evidence.partial.json").exists()
    # protected artifacts still unchanged
    assert file_sha256(ACCEPTED).startswith("3269dfed") and (LEDGER / "accepted.json").is_file()


def test_report_failure_not_applicable_phase1_stops_before_report(tmp_path):
    # Phase-1: sequential_paired_report is NOT called; the function doesn't test report failure
    # but rather that Phase-1 completes without calling the report function.
    calls: list = []
    captured: dict = {}
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)

    def boom_report(**kwargs):
        captured["called"] = True
        raise ValueError("forced recomputation failure")

    manifest = _run(tmp_path, calls, runner=_make_fake_runner(calls, total_supervised=total), report_fn=boom_report, run_id="rep")
    # report_fn was NOT called in Phase-1
    assert "called" not in captured
    # Phase-1 outputs saved successfully
    out_dir = Path(manifest["output_dir"])
    produced = {p.name for p in out_dir.iterdir()}
    assert "evidence.json" in produced
    assert "negative_control_examination.json" in produced
    assert "report_assembly_prerequisites.json" in produced
    assert "manifest.json" in produced
    assert "report.json" not in produced
    assert manifest["complete"] is True


def test_unequal_total_supervised_tokens_rejected(tmp_path):
    calls: list = []

    def unequal(**kwargs):
        base_total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
        n = len(calls)
        return _evidence(kwargs["condition"], kwargs["seed"], total_supervised=base_total + (n % 3),
                         weights_sha=kwargs["base_weights_sha256"])

    def runner(**kwargs):
        calls.append(kwargs)
        return unequal(**kwargs)

    with pytest.raises((RuntimeError, ValueError)):
        _run(tmp_path, calls, runner=runner, run_id="unequal")
    out_dir = tmp_path / "sequential-composition-unequal"
    assert not (out_dir / "report.json").exists() and not (out_dir / "manifest.json").exists()


# ---- output isolation ----
def test_output_isolation_unique_dir_no_overwrite_no_protected_writes(tmp_path):
    calls: list = []
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    runner = _make_fake_runner(calls, total_supervised=total)
    m1 = _run(tmp_path, calls, runner=runner, run_id="same")
    # unique run dir; rerun with same run_id refuses to overwrite existing output
    with pytest.raises(FileExistsError):
        _run(tmp_path, calls, runner=runner, run_id="same")
    # Phase-1 outputs (no report.json)
    out_dir = Path(m1["output_dir"])
    assert (out_dir / "evidence.json").exists()
    assert (out_dir / "negative_control_examination.json").exists()
    assert (out_dir / "report_assembly_prerequisites.json").exists()
    assert (out_dir / "manifest.json").exists()
    # output written only under the unique run dir; checkpoint dir not used as output
    assert Path(m1["output_dir"]).parent == tmp_path.resolve()
    # nothing written into accepted/protected locations
    assert not (ACCEPTED.parent / ("sequential-composition-" + "same")).exists()
    assert not (LEDGER / ("sequential-composition-" + "same")).exists()


@pytest.mark.parametrize("bad_root", [lambda t: ACCEPTED.parent, lambda t: LEDGER, lambda t: ROOT / "output" / "academy",
                                       lambda t: ROOT / "output" / "character-cvc-assembly-v1", lambda t: ROOT / "datasets"])
def test_output_dir_inside_protected_paths_rejected(tmp_path, bad_root):
    calls: list = []
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    with pytest.raises(ValueError):
        exec_mod.execute(checkpoint=ACCEPTED, accepted_ledger=LEDGER, output_dir=bad_root(tmp_path),
                         steps=STEPS, token_budget=TOKEN_BUDGET, length=LENGTH, learning_rate=2e-4, max_new_tokens=96,
                         per_stage_train=8, per_stage_eval=4, composition=8, calibration=4, negative_controls=4,
                         negative_controls_flat=True, not_compute_only=True,
                         run_condition_seed_fn=_make_fake_runner(calls, total_supervised=total), run_id="x")


# ---- no silent defaults / preserved safety ----
def test_steps_and_token_budget_required_no_silent_four_step_default(tmp_path):
    with pytest.raises(TypeError):
        exec_mod.execute(checkpoint=ACCEPTED, accepted_ledger=LEDGER, output_dir=tmp_path, length=LENGTH,
                         learning_rate=2e-4, max_new_tokens=96, per_stage_train=8, per_stage_eval=4,
                         composition=8, calibration=4, negative_controls=4)  # missing steps + token_budget
    with pytest.raises(ValueError):
        exec_mod.execute(checkpoint=ACCEPTED, accepted_ledger=LEDGER, output_dir=tmp_path, steps=0,
                         token_budget=TOKEN_BUDGET, length=LENGTH, learning_rate=2e-4, max_new_tokens=96,
                         per_stage_train=8, per_stage_eval=4, composition=8, calibration=4, negative_controls=4,
                         run_condition_seed_fn=lambda **k: None)
    # Phase-1: negative_controls_flat and not_compute_only are OPTIONAL (None allowed), not required booleans
    # No assertion - they are deliberately left unadjudicated for later review
    total = TOKEN_BUDGET * STEPS * len(SEQUENTIAL_STAGES)
    exec_mod.execute(checkpoint=ACCEPTED, accepted_ledger=LEDGER, output_dir=tmp_path, steps=STEPS,
                     token_budget=TOKEN_BUDGET, length=LENGTH, learning_rate=2e-4, max_new_tokens=96,
                     per_stage_train=8, per_stage_eval=4, composition=8, calibration=4, negative_controls=4,
                     negative_controls_flat=None, not_compute_only=None,
                     run_condition_seed_fn=_make_fake_runner([], total_supervised=total))


def test_cli_requires_execute_and_steps_and_does_not_start_training(capsys, tmp_path):
    # no --execute -> refuse; no training
    with pytest.raises(SystemExit):
        exec_mod.main(["--checkpoint", str(ACCEPTED), "--accepted-ledger", str(LEDGER), "--output-dir", str(tmp_path),
                       "--steps", "8", "--token-budget", "512"])
    # missing required --steps / --token-budget -> argparse error (exit code 2)
    with pytest.raises(SystemExit):
        exec_mod.main(["--execute", "--checkpoint", str(ACCEPTED), "--accepted-ledger", str(LEDGER),
                       "--output-dir", str(tmp_path), "--token-budget", "512"])
    assert not any(tmp_path.iterdir())


def test_existing_dry_run_and_safety_behavior_preserved(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import sequential_compositional_experiment as runner
    # existing dry-run untouched: still no training/writes; --execute still rejected
    with pytest.raises(SystemExit):
        runner.main(["--execute", "--checkpoint", str(ACCEPTED)])
    integrity = runner.verify_checkpoint_integrity(str(ACCEPTED), None)
    assert integrity["weights_only_load"] is True and integrity["accepted_base_unchanged"] is True
    before = len(list(tmp_path.iterdir()))
    report = runner.dry_run(base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64, tokenizer_vocab_size=4096,
                            dataset=__import__("mentra.memory.synthetic", fromlist=["generate_synthetic"]).generate_synthetic(),
                            base_weights_sha256="c" * 64, token_budget=4096, steps=4, length=512)
    assert report["dry_run"] is True and report["executed"] is False and report["trains"] is False
    assert report["writes"] is False and report["sealed_access"] is False
    assert len(list(tmp_path.iterdir())) == before
