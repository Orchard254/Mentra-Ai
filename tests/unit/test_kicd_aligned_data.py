"""Structural and independently checked sample answers for original KICD-aligned lessons.

These tests establish consistency, not KICD endorsement or student mastery.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data" / "curricula" / "kicd_aligned_v1"
LEVELS = ("PP1", "PP2", "G1", "G2", "G3")


def records(filename: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (PACK / filename).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def data():
    lessons = records("lessons.jsonl")
    train = records("train_guided.jsonl") + records("train_independent.jsonl")
    dev = records("public_diagnostic.jsonl")
    return lessons, train, dev


def test_kicd_pack_is_active_default():
    active = json.loads((PACK.parent / "active_curriculum.json").read_text(encoding="utf-8"))
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    assert active["educational_default"] == "kicd_aligned_v1/manifest.json"
    assert active["engineering_diagnostics"] == "attempt_first_v1/manifest.json"
    assert active["training_approved"] is False
    assert manifest["status"] == "original_content_draft_not_KICD_approved"


def test_grade_inventory_and_source_separation():
    lessons, train, dev = data()
    ids = {row["id"] for row in lessons}
    assert len(ids) == 36 and len(train) == 432 and len(dev) == 180
    assert [sum(row["stage"] == x for row in lessons) for x in LEVELS] == [6, 6, 8, 8, 8]
    all_rows = [*train, *dev]
    prompts = [x["student_first_attempt"]["prompt"] for x in all_rows]
    assert len(set(prompts)) == len(prompts), "duplicate or leaked prompt across splits"
    assert len({x["id"] for x in all_rows}) == len(all_rows)
    assert all(x["lesson_id"] in ids for x in all_rows)
    assert all(x["is_sealed_exam"] is False for x in all_rows)
    assert all(x["approved_for_neural_training"] is False for x in all_rows)
    assert all(list(x["student_first_attempt"]) == ["prompt"] for x in all_rows)
    assert all(isinstance(x["teacher_only"]["expected_answer"], str) for x in all_rows)
    assert all(row["split"] == "train" for row in train)
    assert all(row["split"] == "public_development" for row in dev)
    assert all(len(x["teaching"]["progressive_hints"]) == 5 for x in lessons)
    assert all(len(x["teaching"]["worked_examples"]) == 2 for x in lessons)


def test_no_explicit_early_grade_word_class_drills():
    _, train, dev = data()
    forbidden = re.compile(r"\b(?:SUBJECT|OBJECT|VERB|ADJECTIVE|NOUN)\s*\?", re.I)
    assert not any(forbidden.search(r["student_first_attempt"]["prompt"]) for r in [*train, *dev])


def computed_answer(row: dict) -> str | None:
    key = row["lesson_id"]
    p = row["student_first_attempt"]["prompt"]
    m = None
    if key == "PP1-MATH-SORT":
        m = re.search(r"sees: ([a-z]+) ([a-z]+), ([a-z]+) ([a-z]+), \1 ([a-z]+)\.", p)
        if m:
            return f"{m[2]} and {m[5]}"
    if key == "G1-MATH-SHAPE":
        m = re.search(r"which shape has (\d+) straight sides: ([a-z]+) or ([a-z]+)\?", p)
        if m:
            sides = {"triangle": 3, "square": 4, "rectangle": 4, "circle": 0}
            return m[2] if sides.get(m[2]) == int(m[1]) else None
    if key.endswith("-MATH-COUNT"):
        return str(p.count("●"))
    if key == "PP2-MATH-ADD":
        m = re.search(r"has (\d+) .+ and receives (\d+) more", p)
        if m:
            return str(int(m[1]) + int(m[2]))
    if key == "G1-MATH-NUMBER":
        m = re.search(r"Count forward: (\d+),", p)
        if not m:
            m = re.search(r"line after (\d+)", p)
        if m:
            return str(int(m[1]) + 1)
    if key == "G1-MATH-ADD":
        m = re.search(r"picks (\d+) .+ and (\d+) ", p)
        if m:
            return str(int(m[1]) + int(m[2]))
    if key == "G1-MATH-SUB":
        m = re.search(r"had (\d+) .+ gave away (\d+)", p)
        if m:
            return str(int(m[1]) - int(m[2]))
    if key == "G2-MATH-ADD":
        m = re.search(r"counts (\d+) .+ and (\d+) ", p)
        if m:
            return str(int(m[1]) + int(m[2]))
    if key == "G2-MATH-SUB":
        m = re.search(r"has (\d+) .+ sells (\d+)", p)
        if m:
            return str(int(m[1]) - int(m[2]))
    if key == "G2-MATH-MONEY":
        values = re.findall(r"for KSh (\d+)", p)
        if len(values) == 2:
            return str(sum(map(int, values)))
    if key == "G2-MATH-TIME":
        m = re.search(r"begins at (\d+):00. What time is (\d+) hour", p)
        if m:
            return f"{int(m[1]) + int(m[2])}:00"
    if key == "G3-MATH-MULT":
        m = re.search(r"has (\d+) baskets with (\d+) ", p)
        if m:
            return str(int(m[1]) * int(m[2]))
    if key == "G3-MATH-CHANGE":
        m = re.search(r"pays KSh 100 .+ KSh (\d+)", p)
        if m:
            return str(100 - int(m[1]))
    if key == "G3-MATH-LENGTH":
        m = re.search(r"of (\d+) cm and (\d+) cm", p)
        if m:
            return str(int(m[1]) + int(m[2]))
    if key == "G3-SW-READ":
        m = re.search(
            r'alipanda (.+?) katika bustani. Kisha akamwagilia mimea hiyo', p
        )
        if m:
            return m[1]
    return None


def test_math_answers_and_kiswahili_are_consistent():
    _, train, dev = data()
    selected = [r for r in [*train, *dev] if "MATH" in r["lesson_id"] or r["lesson_id"] == "G3-SW-READ"]
    validated = 0
    for r in selected:
        expected = computed_answer(r)
        assert expected is not None, f"unverifiable {r['id']}"
        assert expected == r["teacher_only"]["expected_answer"], r["id"]
        if r["lesson_id"] == "G3-SW-READ":
            assert "maji ya kunywa" not in r["student_first_attempt"]["prompt"]
            assert "kikapu cha matunda" not in r["student_first_attempt"]["prompt"]
        validated += 1
    assert validated >= 220
