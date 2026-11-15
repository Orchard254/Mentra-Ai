"""Complete attempt-first lesson transaction; recovery never restarts teaching."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, load, save, tokenizer_from_state
from ..artifacts.runs import atomic_text, run_lock
from ..curriculum.coaching import coach
from ..curriculum.progression import (accepted_lessons, checkpoint_ref, decide, initialize,
                                      prerequisites, read_ledger, write_ledger)
from ..data.lessons import Lesson
from ..evaluation.exercises import assess
from ..evaluation.graduation import graduation
from ..inference.student import Student
from ..memory.continual import replay_exercises, retention
from ..modeling.language import LanguageConfig
from ..tokenization.bpe import ByteBPE, digest
from ..training.exercises import checkpoint_for, engine_identity, train_exercises
from ..training.language import LanguageOptions


def options_for(lesson: Lesson, model: dict, *, seed: int, device: str) -> LanguageOptions:
    cfg = lesson.manifest["training"]
    return LanguageOptions(experiment=True, model=model, total_steps=cfg["steps"],
        sequence_length=model["context_size"], batch_size=cfg["batch_size"],
        gradient_accumulation=cfg["gradient_accumulation"], learning_rate=cfg["learning_rate"],
        clip_norm=cfg["clip_norm"], lesson_id=lesson.manifest["id"], stages=(lesson.manifest["stage"],),
        max_runtime_seconds=cfg["max_seconds"], seed=seed, device=device)


def run_lesson(manifest: str | Path, out: str | Path, ledger: str | Path, *,
               checkpoint: str | Path | None = None, checkpoint_sha256: str | None = None,
               tokenizer_path: str | Path | None = None, experiment: bool = False,
               prior_manifests: tuple[str | Path, ...] = (),
               seed: int = 42, device: str = "cpu", method: str = "attempt-first",
               resume: bool = False, stop_after: int | None = None) -> dict:
    """Never changes accepted external checkpoints; own ledger advances only after gates."""
    lesson = Lesson.load(manifest)
    out, ledger = Path(out).resolve(), Path(ledger).resolve()
    if out == ledger.parent:
        raise ValueError("use a distinct ledger directory and lesson output directory")
    with run_lock(ledger.parent), run_lock(out):
        return _run(lesson, str(Path(manifest).resolve()), out, ledger, checkpoint=checkpoint,
                    checkpoint_sha256=checkpoint_sha256, tokenizer_path=tokenizer_path,
                    prior_manifests=prior_manifests,
                    experiment=experiment, seed=seed, device=device, method=method,
                    resume=resume, stop_after=stop_after)


def _run(lesson, manifest, out, ledger, *, checkpoint, checkpoint_sha256, tokenizer_path, prior_manifests,
         experiment, seed, device, method, resume, stop_after):
    started = time.perf_counter()
    if method not in {"attempt-first", "teach-first"}:
        raise ValueError("invalid learning method")
    if experiment and not lesson.manifest["engineering_only"]:
        raise ValueError("--experiment requires engineering_only lessons; experimental roots cannot grant official graduation")
    registration = out / "contract.json"
    baseline_paths = tuple(str(Path(p).resolve()) for p in prior_manifests)
    baselines = tuple(Lesson.load(p) for p in baseline_paths)
    if any(b.manifest["engineering_only"] != lesson.manifest["engineering_only"] for b in baselines):
        raise ValueError("engineering-only baseline data cannot substitute for official prior-skill evidence")
    request = {"lesson_sha256": lesson.sha256, "seed": seed, "device": device,
               "method": method, "experiment": experiment, "engine": engine_identity(),
               "baselines": [b.sha256 for b in baselines]}
    if registration.exists():
        contract = json.loads(registration.read_text(encoding="utf-8"))
        if contract["request"] != request or contract["ledger"] != str(ledger):
            raise ValueError("run contract changed; exact recovery requires original settings and data")
        if not resume:
            raise ValueError("output already registered; use --resume, never silently repeat an examination")
        parent = contract["parent"]
        if checkpoint and (file_sha256(checkpoint) != parent["sha256"]):
            raise ValueError("requested checkpoint differs from original parent")
        if (out / "report.json").exists():
            result = json.loads((out / "report.json").read_text(encoding="utf-8"))
            ref = result["candidate"]
            load(ref["path"], expected_sha256=ref["sha256"])
            return result
        record = read_ledger(ledger)
        # A crash after the atomic decision must not score or advance again.
        decisions = [h for h in record["history"] if h["run_id"] == contract["run_id"]]
        if decisions and (out / "pending-report.json").exists():
            report = json.loads((out / "pending-report.json").read_text(encoding="utf-8"))
            return publish_report(out, {**report, "decision": decisions[0]})
        if record["safe_checkpoint"] != parent:
            raise ValueError("safe parent changed since interrupted lesson")
        options = LanguageOptions(**contract["options"])
        latest = out / "training" / "progress.json"
        recovery = load(checkpoint_for(out / "training")) if latest.exists() else None
        origin = recovery or load(parent["path"], expected_sha256=parent["sha256"])
        tokenizer = tokenizer_from_state(origin)
        if tokenizer_path and ByteBPE.load(tokenizer_path).sha256 != tokenizer.sha256:
            raise ValueError("requested tokenizer differs from saved state")
        student = Student(options, tokenizer, origin=origin, exact=bool(recovery),
                          optimizer_policy=lesson.manifest["training"]["optimizer_policy"])
    else:
        if resume:
            raise ValueError("no registered lesson to recover")
        if ledger.exists():
            record = read_ledger(ledger)
            if baselines and [b.sha256 for b in baselines] != [b["dataset_sha256"] for b in record.get("baselines", [])]:
                raise ValueError("cannot change baseline evidence in an existing lineage")
            parent = record["safe_checkpoint"]
            if checkpoint and (not checkpoint_sha256 or file_sha256(checkpoint) != checkpoint_sha256 or
                               checkpoint_sha256 != parent["sha256"]):
                raise ValueError("requested checkpoint is not the trusted safe ledger head")
            origin = load(parent["path"], expected_sha256=parent["sha256"])
            tokenizer = tokenizer_from_state(origin)
            model = origin["config"]
        elif checkpoint:
            if not checkpoint_sha256:
                raise ValueError("trusted checkpoint SHA-256 is required")
            origin = load(checkpoint, expected_sha256=checkpoint_sha256)
            tokenizer, model = tokenizer_from_state(origin), origin["config"]
            parent = checkpoint_ref(checkpoint)
        else:
            if not experiment:
                raise ValueError("new initialization requires explicit --experiment; otherwise supply trusted checkpoint")
            origin = None
            tokenizer = ByteBPE.load(tokenizer_path) if tokenizer_path else ByteBPE(
                (), tuple((e.id, e.fingerprint) for e in lesson.split("train")))
            model = {"profile": "experiment", "vocab_size": max(260, tokenizer.vocab_size), "context_size": 512,
                     "n_layers": 1, "d_model": 32, "n_heads": 2, "intermediate": 64}
        if tokenizer_path and ByteBPE.load(tokenizer_path).sha256 != tokenizer.sha256:
            raise ValueError("frozen tokenizer mismatch")
        options = options_for(lesson, model, seed=seed, device=device)
        if not ledger.exists() and not lesson.manifest["engineering_only"]:
            canonical = asdict(LanguageConfig())
            if any(model.get(key) != value for key, value in canonical.items() if key != "profile"):
                raise ValueError("official curriculum requires the preserved native target architecture and frozen 4096 tokenizer")
        if (origin and origin["global_step"] and not ledger.exists() and not baselines and
            not lesson.manifest["engineering_only"]):
            raise ValueError("trained imported parent requires --prior-manifest data for rehearsal and retention")
        if any(e.fingerprint in {receipt[1] for receipt in tokenizer.sources}
               for e in lesson.exercises if e.partition != "train"):
            raise ValueError("evaluation record leaked into tokenizer fitting")
        student = Student(options, tokenizer, origin=origin,
                          optimizer_policy=lesson.manifest["training"]["optimizer_policy"])
        if origin is None:
            root = save(student.session.snapshot(step=0, history=[], sources={"root": lesson.sha256}),
                        out / "root" / uuid.uuid4().hex)
            parent = checkpoint_ref(root)
        if not ledger.exists():
            record = initialize(ledger, parent, engineering_only=lesson.manifest["engineering_only"],
                                baselines=baselines, baseline_paths=baseline_paths)
        reasons = prerequisites(lesson, record)
        if reasons:
            atomic_json({"status": "blocked", "reasons": reasons}, out / "blocked.json")
            raise ValueError("; ".join(reasons))
        if any(e["skill"] == lesson.manifest["skill"] for e in record.get("active", {}).values()):
            raise ValueError("skill has an interrupted active run; recover it rather than starting another")
        contract = {"schema": "mentra-exercise-run-contract-v1", "request": request,
                    "lesson": lesson.manifest, "dataset_hashes": lesson.file_hashes,
                    "parent": parent, "options": asdict(options), "ledger": str(ledger),
                    "run_id": digest({"out": str(out), "request": request, "parent": parent})}
        atomic_json(contract, registration)
        record.setdefault("active", {})[contract["run_id"]] = {
            "skill": lesson.manifest["skill"], "lesson": lesson.manifest["id"], "output": str(out)}
        write_ledger(ledger, record)
        record = read_ledger(ledger)
        recovery = None
    reasons = prerequisites(lesson, record)
    if reasons:
        raise ValueError("; ".join(reasons))
    prior = accepted_lessons(record)
    replay = replay_exercises(prior, lesson)
    if prior and not replay:
        raise ValueError("continuation requires previous-lesson rehearsal")
    teaching_path = out / "teaching.json"
    if teaching_path.exists():
        teaching = json.loads(teaching_path.read_text(encoding="utf-8"))
    elif recovery:
        raise ValueError("recovery missing original attempt/teaching log")
    else:
        before = retention(student, prior)
        pool = lesson.split("train")
        if lesson.manifest["hint_policy"]["diagnostic_feedback"]:
            pool += lesson.split("diagnostic")
        teaching = {"retention_before": before, "coaching": coach(
            student, pool, lesson.manifest["hint_policy"], limit=lesson.manifest["evaluation"]["max_new_tokens"],
            method=method), "assessment_seconds": time.perf_counter() - started}
        atomic_json(teaching, teaching_path)
    if recovery and recovery["step"] == lesson.manifest["training"]["steps"]:
        training = {"checkpoint": str(checkpoint_for(out / "training")),
                    "costs": recovery["exercise_costs"], "loss_history": recovery["loss_history"], "complete": True}
    else:
        training = train_exercises(student, lesson, out / "training", replay=replay, parent=parent,
                                   recovery=recovery, stop_after=stop_after, teaching=teaching)
    if not training["complete"]:
        return {"status": "interrupted_for_recovery", "training": training, "run_id": contract["run_id"]}
    candidate = checkpoint_ref(training["checkpoint"])
    assessments = {}
    for partition in ("train", "diagnostic", "validation", "transfer", "examination"):
        assessments[partition] = cached_assessment(student, lesson, partition, out, ledger, record,
                                                  contract["run_id"], candidate)
    after = retention(student, prior)
    reasons = graduation(lesson, assessments, teaching["retention_before"], after, training)
    # Re-read after examination reservation writes; still the same safe head.
    record = read_ledger(ledger)
    report = {"schema": "mentra-attempt-first-report-v1", "run_id": contract["run_id"],
              "engineering_status": "passed", "engineering_only": lesson.manifest["engineering_only"],
              "lesson": lesson.manifest, "dataset_sha256": lesson.sha256, "dataset_hashes": lesson.file_hashes,
              "parent": parent, "candidate": candidate, "teaching": teaching, "training": training,
              "assessments": assessments, "retention_before": teaching["retention_before"], "retention_after": after,
              "replay_ids": [e.id for e in replay], "warnings": list(lesson.warnings),
              "runtime": student.session.runtime.identity(), "elapsed_seconds": time.perf_counter() - started,
              "inference_costs": inference_costs(student, teaching, assessments, after),
              "learning_efficiency": {
                  "post_practice_accuracy_per_new_label": assessments["train"]["accuracy"] / training["costs"]["new_labels"],
                  "transfer_accuracy_per_optimizer_update": assessments["transfer"]["accuracy"] / training["costs"]["updates"],
                  "scope": "descriptive bounded-run ratios, not causal efficiency or evidence of mastery"},
              "limitations": ["Engineering fixtures never grant official Academy graduation.",
                              "Public retention probes are not sealed confirmation.",
                              "Passing this pipeline does not establish understanding or general intelligence."]}
    atomic_json(report, out / "pending-report.json")
    decision = decide(ledger, record, run_id=contract["run_id"], lesson=lesson, manifest=manifest,
                      candidate=candidate, reasons=reasons, report=str(out / "report.json"))
    if file_sha256(parent["path"]) != parent["sha256"]:
        raise ValueError("safe parent checkpoint changed")
    return publish_report(out, {**report, "decision": decision})


def inference_costs(student, teaching, assessments, after):
    attempts = [event for trace in teaching["coaching"]["traces"] for event in trace["events"]
                if event["event"] == "attempt"]
    evaluation = [row["response"] for result in (*assessments.values(), *after.values(),
                  *teaching["retention_before"].values()) for row in result["raw"]]
    responses = [event["response"] for event in attempts] + evaluation
    first = [event["response"] for event in attempts if event["phase"] == "first_independent"]
    guidance_events = [event for trace in teaching["coaching"]["traces"] for event in trace["events"]
                       if event["event"] == "guidance"]
    return {"neural_generations": len(responses),
            "prompt_tokens": sum(1 + len(student.tokenizer.encode(r["prompt"])) for r in responses),
            "generated_tokens": sum(len(r["token_ids"]) for r in responses),
            "independent_initial_generations": len(first),
            "initial_assessment_generated_tokens": sum(len(r["token_ids"]) for r in first),
            "guidance_events": len(guidance_events),
            "guidance_tokens_shown": sum(len(student.tokenizer.encode(e["text"])) for e in guidance_events),
            "worked_solution_exposures": sum(e["level"] >= 4 for e in guidance_events)}


def cached_assessment(student, lesson, partition, out, ledger, record, run_id, candidate):
    path = out / f"assessment-{partition}.json"
    identity = {"candidate": candidate["sha256"], "dataset": lesson.sha256, "partition": partition}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError("cached assessment identity mismatch")
        return saved["result"]
    if partition == "examination":
        # Reserve before inference. A crash without a durable result fails closed.
        key = digest({"examination": lesson.file_hashes["examination"], "skill": lesson.manifest["skill"]})
        record = read_ledger(ledger)
        if key in record["exam_reservations"]:
            raise ValueError("protected examination already consumed/reserved; do not optimize against its answers")
        record["exam_reservations"][key] = {"run_id": run_id, **identity}
        write_ledger(ledger, record)
    result = assess(student, lesson.split(partition), limit=lesson.manifest["evaluation"]["max_new_tokens"])
    atomic_json({"identity": identity, "result": result}, path)
    return result


def publish_report(out, report):
    atomic_json(report, out / "report.json")
    decision = report["decision"]
    accuracy = report["assessments"]
    costs = report["training"]["costs"]
    lines = [f"# {report['lesson']['title']}", "", f"Engineering: {report['engineering_status']}",
             f"Learning decision: {decision['status']}", f"Reasons: {decision['reasons'] or 'configured gates met'}",
             f"Engineering-only: {report['engineering_only']}", "",
             f"First independent attempt: {report['teaching']['coaching']['first_attempt_accuracy']}",
             *[f"{name}: {accuracy[name]['accuracy']} ({accuracy[name]['count']} examples)"
               for name in ("train", "validation", "transfer", "examination")],
             f"Updates: {costs['updates']}; supervised new/replay tokens: {costs['new_labels']}/{costs['replay_labels']}",
             f"Measured parameter delta (sum of step L2): {costs['parameter_delta_l2']}",
             f"Parent: {report['parent']['sha256']}", f"Candidate: {report['candidate']['sha256']}", "",
             "Raw, unedited neural outputs and hint events are in report.json.",
             "Pipeline success is not evidence of mastery, intelligence, or general continual learning."]
    atomic_text("\n".join(lines) + "\n", out / "summary.md")
    return report
