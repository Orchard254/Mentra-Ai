"""Answer-only supervised updates through the existing native V2 Session."""
from __future__ import annotations

import hashlib
import math
import time
import uuid
from pathlib import Path

import torch

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, save, weights_digest
from ..artifacts.runs import recover
from ..curriculum.coaching import guidance
from ..data.lessons import Exercise, Lesson
from ..inference.student import problem_prompt
from ..tokenization.bpe import digest


def engine_identity() -> str:
    root = Path(__file__).resolve().parents[1]
    files = ("training/exercises.py", "training/session.py", "modeling/language.py",
             "tokenization/bpe.py", "inference/student.py", "curriculum/coaching.py",
             "data/lessons.py", "curriculum/strategies.py", "memory/continual.py", "evaluation/exercises.py",
             "evaluation/graduation.py", "curriculum/progression.py", "orchestration/runner.py",
             "artifacts/language.py", "training/language.py", "infrastructure/runtime.py")
    return digest({"torch": str(torch.__version__),
                   "source": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files}})


def checkpoint_for(output: str | Path) -> Path:
    """Verify the atomic cursor; never guess a partially written/orphan step."""
    _, pointer = recover(output)
    return Path(output) / pointer["checkpoint"]


def supervised(exercise: Exercise, tokenizer, context: int, *, assistance: str = "",
               allow_diagnostic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if exercise.partition != "train" and not (allow_diagnostic and exercise.partition == "diagnostic"):
        raise ValueError("only verified TRAIN or explicitly authorized diagnostic labels may be supervised")
    prompt = [1, *tokenizer.encode(problem_prompt(exercise.problem, assistance))]
    answer = [*tokenizer.encode(exercise.answer), 2]
    sequence = prompt + answer
    if len(sequence) - 1 > context:
        raise ValueError(f"supervised exercise {exercise.id} exceeds context; no silent truncation")
    x = torch.tensor(sequence[:-1], dtype=torch.long)
    y = torch.tensor([0] * (len(prompt) - 1) + answer, dtype=torch.long)
    return x, y


def _batch(rows: list[tuple[torch.Tensor, torch.Tensor]], size: int):
    batches = []
    for start in range(0, len(rows), size):
        group = rows[start:start + size]
        width = max(len(x) for x, _ in group)
        batches.append(tuple(torch.stack([torch.nn.functional.pad(row[i], (0, width - len(row[i])))
                                         for row in group]) for i in (0, 1)))
    return batches


def first_token_weight_for_example(training_config: dict, *, replay: bool) -> float:
    """Keep a target-lesson decision weight off unrelated prior-skill replay."""
    return 1.0 if replay else float(training_config.get("decision_token_weight", 1.0))


def guided_supervision_for(method: str, step: int) -> bool:
    """Predeclared exposure schedule, not chosen from protected exam outcomes.

    Both methods use identical supervised target labels and optimizer steps.
    Attempt-first emphasizes independent corrected practice (3 of 4 updates);
    teach-first emphasizes worked guidance (3 of 4). Coaching chronology alone
    does not alter weights, so without an exposure distinction the two arms
    collapse into identical neural training, invalidating a pedagogy comparison.
    """
    if method not in {"attempt-first", "teach-first"} or step < 1:
        raise ValueError("invalid teaching method or update index")
    return step % 4 == 0 if method == "attempt-first" else step % 4 != 0


def train_exercises(student, lesson: Lesson, output: str | Path, *, replay: tuple[Exercise, ...] = (),
                    parent: dict | None = None, recovery: dict | None = None,
                    stop_after: int | None = None, teaching: dict | None = None) -> dict:
    """New-lesson reset/continuation differs from exact recovery of this schedule."""
    session = student.session
    cfg, policy = lesson.manifest["training"], lesson.manifest["hint_policy"]
    method = (teaching or {}).get("coaching", {}).get("method", "attempt-first")
    if method not in {"attempt-first", "teach-first"}:
        raise ValueError("unknown learning method in teaching receipts")
    strategy_contract = lesson.manifest.get("strategy_learning")
    pool = lesson.split("train")
    if policy["diagnostic_feedback"]:
        pool += lesson.split("diagnostic")
    if not pool:
        raise ValueError("no teaching examples")
    target_pools = {}
    if strategy_contract:
        target_pools = {target: [i for i, e in enumerate(pool)
                         if e.strategy is not None and e.strategy.target == target]
                        for target in strategy_contract["required_targets"]}
        if any(not candidates for candidates in target_pools.values()):
            raise ValueError("verified train examples required for both learning targets")
    if len({e.id for e in replay}) != len(replay) or set(e.id for e in replay) & set(e.id for e in pool):
        raise ValueError("replay must be unique and distinct from current exercises")
    if any(e.partition != "train" for e in replay):
        raise ValueError("replay can never contain evaluation labels")
    sources = {"lesson": lesson.sha256, "replay": digest([(e.id, e.fingerprint) for e in replay])}
    if recovery and (recovery.get("exercise_sources") != sources or
                     recovery.get("exercise_engine") != engine_identity() or
                     digest(recovery["protocol"]) != digest(session.options.__dict__)):
        raise ValueError("exact exercise recovery source/engine/protocol mismatch")
    totals = dict(recovery["exercise_costs"]) if recovery else {
        "new_labels": 0, "replay_labels": 0, "input_tokens": 0, "updates": 0,
        "guided_new_examples": 0, "independent_new_examples": 0,
        "examples": {}, "seconds": 0., "parameter_delta_l2": 0.}
    if strategy_contract and not recovery:
        totals["new_labels_by_target"] = {target: 0 for target in strategy_contract["required_targets"]}
    history = list(recovery["loss_history"]) if recovery else []
    start, stop = recovery["step"] if recovery else 0, stop_after or cfg["steps"]
    if not start < stop <= cfg["steps"]:
        raise ValueError("stop must advance within the predeclared schedule")
    # Preflight every supervised example, including all available guidance.
    training_rows = []
    help_levels = {trace["id"]: max((event["level"] for event in trace["events"]
                    if event["event"] == "guidance"), default=0)
                   for trace in (teaching or {}).get("coaching", {}).get("traces", [])}
    guided_rows = []
    for e in pool:
        training_rows.append(supervised(e, student.tokenizer, student.model.cfg.context_size,
                                       allow_diagnostic=policy["diagnostic_feedback"]))
        guided_rows.append(supervised(e, student.tokenizer, student.model.cfg.context_size,
                           assistance=guidance(e, help_levels.get(e.id, policy["max_level"])),
                           allow_diagnostic=policy["diagnostic_feedback"]))
    replay_rows = [supervised(e, student.tokenizer, student.model.cfg.context_size) for e in replay]
    started = time.perf_counter()
    checkpoint = None
    for step in range(start + 1, stop + 1):
        if totals["seconds"] + time.perf_counter() - started > cfg["max_seconds"]:
            raise RuntimeError("lesson runtime exhausted; recover last immutable step within original budget")
        rows, row_first_weights, new_count, old_count = [], [], 0, 0

        def consume(index: int, old: bool, quota: int | None = None):
            nonlocal new_count, old_count
            e = (replay if old else pool)[index]
            x, y = (replay_rows if old else training_rows)[index]
            # Distinct, preregistered instructional exposures for matched arms.
            # The target tokens stay unchanged. Answer budgets remain comparable.
            guided = not old and guided_supervision_for(method, step)
            if guided:
                x, y = guided_rows[index]
            if not old:
                counter = "guided_new_examples" if guided else "independent_new_examples"
                totals[counter] = totals.get(counter, 0) + 1
            y = y.clone()
            if quota is not None:
                positions = (y != 0).nonzero().flatten()
                y[positions[quota:]] = 0
            count = int((y != 0).sum())
            if old:
                old_count += count
            else:
                new_count += count
                if strategy_contract:
                    target = e.strategy.target
                    by_target = totals.setdefault("new_labels_by_target", {})
                    by_target[target] = by_target.get(target, 0) + count
            totals["examples"][e.id] = totals["examples"].get(e.id, 0) + 1
            rows.append((x, y))
            if "decision_token_weight" in cfg:
                row_first_weights.append(first_token_weight_for_example(cfg, replay=old))

        for slot in range(cfg["batch_size"] * cfg["gradient_accumulation"]):
            if strategy_contract:
                required = strategy_contract["required_targets"]
                target = required[(step + slot) % len(required)]
                candidates = target_pools[target]
                index = candidates[int(torch.randint(len(candidates), (), generator=session.rng))]
            else:
                index = int(torch.randint(len(pool), (), generator=session.rng))
            consume(index, False)
        if replay:
            fraction = lesson.manifest["replay"]["fraction"]
            required = math.ceil((totals["new_labels"] + new_count) * fraction / (1 - fraction)) - totals["replay_labels"]
            while old_count < required:
                consume(int(torch.randint(len(replay), (), generator=session.rng)), True, required - old_count)
        before = [p.detach().clone() for p in student.model.parameters()]
        batches = _batch(rows, cfg["batch_size"])
        if "decision_token_weight" in cfg:
            weight_batches = [
                torch.tensor(row_first_weights[start:start + cfg["batch_size"]], dtype=torch.float32)
                for start in range(0, len(row_first_weights), cfg["batch_size"])
            ]
            metric = session.update(batches, first_label_weights=weight_batches)
        else:
            metric = session.update(batches)
        delta = math.sqrt(sum(float((p.detach() - b).double().square().sum())
                              for p, b in zip(student.model.parameters(), before)))
        if not math.isfinite(delta) or delta == 0:
            raise RuntimeError("optimizer produced no finite neural parameter change")
        totals["parameter_delta_l2"] += delta
        if metric["labels"] != new_count + old_count:
            raise RuntimeError("supervised token accounting mismatch")
        totals["new_labels"] += new_count; totals["replay_labels"] += old_count
        totals["input_tokens"] += metric["input_tokens"]; totals["updates"] += 1
        history.append({"step": step, **metric, "new_labels": new_count, "replay_labels": old_count,
                        "parameter_delta_l2": delta})
        costs = {**totals, "seconds": totals["seconds"] + time.perf_counter() - started}
        state = session.snapshot(step=step, history=history, sources=sources, parent=parent, extra={
            "exercise_engine": engine_identity(), "exercise_sources": sources, "exercise_costs": costs,
            "exercise_teaching": teaching, "optimizer_policy": cfg["optimizer_policy"],
            "run_schema": "mentra-exercise-run-v1", "engineering_only": lesson.manifest["engineering_only"]})
        # Independent directories avoid stale native write locks or orphan step
        # collisions after process death. Only the atomic cursor publishes a step.
        output = Path(output)
        checkpoint = save(state, output / "snapshots" / uuid.uuid4().hex)
        atomic_json({"checkpoint": str(checkpoint.relative_to(output)), "sha256": file_sha256(checkpoint)},
                    output / "progress.json")
    totals["seconds"] += time.perf_counter() - started
    return {"checkpoint": str(checkpoint), "costs": totals, "loss_history": history,
            "weights_sha256": weights_digest(student.model), "complete": stop == cfg["steps"]}
