"""Bounded attempt/feedback/guidance state machine; no synthetic student answers."""
from __future__ import annotations

from ..data.lessons import Exercise
from ..evaluation.exercises import grade
from .strategies import strategy_guidance


def guidance(exercise: Exercise, level: int) -> str:
    content = [hint for n, hint in exercise.hints if n <= level]
    content.extend(strategy_guidance(exercise.strategy, level))
    if level >= 3:
        content.append(exercise.explanation)
    if level >= 4:
        content.extend(exercise.worked_steps)
        content.append("Verified worked answer: " + exercise.answer)
        if exercise.illustration:
            content.append(exercise.illustration)
    return "\n".join(content)


def coach(student, exercises: tuple[Exercise, ...], policy: dict, *, limit: int,
          method: str = "attempt-first") -> dict:
    if method not in {"attempt-first", "teach-first"}:
        raise ValueError("unknown teaching method")
    traces = []
    for exercise in exercises:
        if exercise.partition not in {"train", "diagnostic"}:
            raise ValueError("evaluation exercises cannot enter teaching")
        if exercise.partition == "diagnostic" and not policy["diagnostic_feedback"]:
            raise ValueError("diagnostic feedback not authorized")
        events = []

        def attempt(level: int, help_text: str, phase: str):
            response = student.respond(exercise.problem, assistance=help_text, limit=limit)
            correct = grade(exercise, response)
            events.append({"event": "attempt", "phase": phase, "level": level,
                           "response": response, "correct": correct})
            feedback = {"event": "feedback", "correct": correct}
            if not correct and exercise.strategy is not None:
                feedback.update(review_phase=exercise.strategy.review_phase,
                                review_source="teacher_annotation_not_neural_diagnosis")
            events.append(feedback)
            return correct

        if method == "teach-first":
            shown = guidance(exercise, 4)
            events.append({"event": "guidance", "level": 4, "text": shown})
            correct = attempt(4, shown, "initial_assisted")
        else:
            correct = attempt(0, "", "first_independent")
        attempts = 1
        if not correct:
            levels = [n for n, _ in exercise.hints if n <= policy["max_level"]]
            if policy["max_level"] and not levels:
                raise ValueError("no hints available within configured budget")
            for level in levels:
                shown = guidance(exercise, level)
                events.append({"event": "guidance", "level": level, "text": shown})
                for _ in range(policy["attempts_per_level"]):
                    if attempts >= policy["max_attempts"]:
                        break
                    correct = attempt(level, shown, "hint_assisted")
                    attempts += 1
                    if correct:
                        break
                if correct or attempts >= policy["max_attempts"]:
                    break
        # Assistance removal is a practice event, never an unseen independent exam.
        if any(e["event"] == "guidance" for e in events) and attempts < policy["max_attempts"]:
            attempt(0, "", "faded_practice")
        traces.append({"id": exercise.id, "partition": exercise.partition, "events": events,
                       "help_required": max(e["level"] for e in events if e["event"] == "attempt")})
    return {"method": method, "traces": traces,
            "first_attempt_accuracy": _accuracy(traces, "first_independent"),
            "assisted_by_level": {str(n): _accuracy(traces, "hint_assisted", n) for n in range(1, 6)}}


def _accuracy(traces: list[dict], phase: str, level: int | None = None) -> dict:
    events = [e for t in traces for e in t["events"] if e["event"] == "attempt" and
              e["phase"] == phase and (level is None or e["level"] == level)]
    return {"count": len(events), "accuracy": sum(e["correct"] for e in events) / len(events) if events else None}
