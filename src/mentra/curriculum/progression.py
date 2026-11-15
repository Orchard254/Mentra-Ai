"""Prerequisite evidence and atomic experimental lineage decisions."""
from __future__ import annotations

import json
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, load
from ..data.lessons import Lesson
from ..tokenization.bpe import digest

SCHEMA = "mentra-exercise-curriculum-v1"


def checkpoint_ref(path: str | Path) -> dict:
    path = Path(path).resolve()
    state = load(path)
    return {"path": str(path), "sha256": file_sha256(path), "weights_sha256": state["weights_sha256"]}


def write_ledger(path: Path, value: dict) -> None:
    value = {key: val for key, val in value.items() if key != "digest"}
    atomic_json({**value, "digest": digest(value)}, path)


def read_ledger(path: str | Path) -> dict:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj.get("schema") != SCHEMA or obj.get("digest") != digest({k: v for k, v in obj.items() if k != "digest"}):
        raise ValueError("invalid curriculum evidence ledger")
    ref = obj["safe_checkpoint"]
    state = load(ref["path"], expected_sha256=ref["sha256"])
    if state["weights_sha256"] != ref["weights_sha256"]:
        raise ValueError("curriculum checkpoint identity mismatch")
    return obj


def initialize(path: Path, parent: dict, *, engineering_only: bool, baselines: tuple[Lesson, ...] = (),
               baseline_paths: tuple[str, ...] = ()) -> dict:
    if path.exists():
        raise ValueError("cannot replace existing curriculum")
    obj = {"schema": SCHEMA, "safe_checkpoint": parent, "engineering_only": engineering_only,
           "competencies": {}, "active": {}, "history": [], "exam_reservations": {},
           "baselines": [{"manifest": path, "dataset_sha256": lesson.sha256}
                         for path, lesson in zip(baseline_paths, baselines)]}
    write_ledger(path, obj)
    return read_ledger(path)


def prerequisites(lesson: Lesson, ledger: dict) -> list[str]:
    reasons = []
    if lesson.manifest["engineering_only"] != ledger["engineering_only"]:
        reasons.append("engineering and official curriculum evidence cannot be mixed")
    for skill in lesson.manifest["prerequisites"]:
        evidence = ledger["competencies"].get(skill)
        expected_status = "accepted_engineering" if ledger["engineering_only"] else "accepted"
        decision_exists = bool(evidence) and any(
            h.get("run_id") == evidence.get("run_id") and h.get("skill") == skill and
            h.get("status") == expected_status for h in ledger["history"])
        if not evidence or evidence.get("status") != "completed" or not decision_exists:
            reasons.append(f"missing prerequisite evidence: {skill}")
    if lesson.manifest["skill"] in ledger["competencies"]:
        reasons.append("competency already completed; use a new skill/lesson contract")
    return reasons


def curriculum_status(lessons: tuple[Lesson, ...], ledger: dict) -> dict:
    skills = {lesson.manifest["skill"]: lesson for lesson in lessons}
    if len(skills) != len(lessons):
        raise ValueError("duplicate curriculum skill IDs")
    visiting, visited = set(), set()

    def visit(skill):
        if skill in visiting:
            raise ValueError("cyclic prerequisites")
        if skill in visited:
            return
        visiting.add(skill)
        for dep in skills[skill].manifest["prerequisites"]:
            if dep in skills:
                visit(dep)
            elif dep not in ledger["competencies"]:
                raise ValueError(f"unknown prerequisite: {dep}")
        visiting.remove(skill); visited.add(skill)
    for skill in skills:
        visit(skill)
    rows = []
    for skill, lesson in skills.items():
        reasons = prerequisites(lesson, ledger)
        completed = skill in ledger["competencies"]
        active = any(e["skill"] == skill for e in ledger.get("active", {}).values())
        failures = [h for h in ledger["history"] if h["skill"] == skill and h["status"] == "rejected"]
        rows.append({"skill": skill, "subject": lesson.manifest["subject"],
                     "status": "completed" if completed else "active" if active else
                     "blocked" if reasons else "failed" if failures else "eligible",
                     "reasons": [] if completed else reasons})
    return {"competencies": rows}


def accepted_lessons(ledger: dict) -> tuple[Lesson, ...]:
    lessons = []
    for evidence in [*ledger.get("baselines", []), *ledger["competencies"].values()]:
        lesson = Lesson.load(evidence["manifest"])
        if lesson.sha256 != evidence["dataset_sha256"]:
            raise ValueError("accepted prior lesson data changed")
        lessons.append(lesson)
    if len({lesson.manifest["skill"] for lesson in lessons}) != len(lessons):
        raise ValueError("duplicate prior skill evidence")
    return tuple(lessons)


def decide(path: Path, ledger: dict, *, run_id: str, lesson: Lesson, manifest: str,
           candidate: dict, reasons: list[str], report: str) -> dict:
    """Caller holds run_lock on ledger directory. Failed candidate never moves safe head."""
    actual = read_ledger(path)
    if actual["digest"] != ledger["digest"]:
        raise ValueError("curriculum moved during training")
    existing = [h for h in ledger["history"] if h["run_id"] == run_id]
    if existing:
        return existing[0]
    state = load(candidate["path"], expected_sha256=candidate["sha256"])
    if state["initial_weights_sha256"] != ledger["safe_checkpoint"]["weights_sha256"]:
        raise ValueError("candidate did not continue safe weights")
    if state["parent"]["sha256"] != ledger["safe_checkpoint"]["sha256"]:
        raise ValueError("candidate parent checkpoint mismatch")
    decision = {"run_id": run_id, "lesson": lesson.manifest["id"], "skill": lesson.manifest["skill"],
                "status": "rejected" if reasons else "accepted_engineering" if ledger["engineering_only"] else "accepted",
                "reasons": reasons, "candidate": candidate, "parent": ledger["safe_checkpoint"],
                "report": report}
    ledger["history"].append(decision)
    ledger.get("active", {}).pop(run_id, None)
    if not reasons:
        ledger["safe_checkpoint"] = candidate
        ledger["competencies"][lesson.manifest["skill"]] = {
            "status": "completed", "manifest": str(Path(manifest).resolve()), "dataset_sha256": lesson.sha256,
            "run_id": run_id, "engineering_only": ledger["engineering_only"]}
    write_ledger(path, ledger)
    return decision
