"""Prerequisite governance: never confuse raw tokenization with mastered knowledge."""
import json
from pathlib import Path

import pytest

from mentra.curriculum.planner import EXPECTED, PLAN_FILE, load_plan, require_teachable, stage_status


def test_lessons_start_from_no_language_and_only_root_stage_is_implemented():
    plan = load_plan()
    assert [x["id"] for x in plan["stages"]] == list(EXPECTED)
    assert plan["stages"][0]["input_mode"] == "raw_byte_continuation"
    assert not plan["stages"][0]["prerequisites"]
    assert [x["stage"] for x in stage_status() if x["can_start_without_accepted_parent"]] == ["K0.P0"]
    assert all(x["mastered"] is False for x in stage_status())
    require_teachable("K0.P0")
    for stage in ("K0.P1", "K0.P2A", "K0.P2B", "K0.P3", "K1"):
        with pytest.raises(ValueError, match="prerequisite"):
            require_teachable(stage)
    with pytest.raises(ValueError, match="unknown"):
        require_teachable("K9")


def test_plan_rejects_skipping_order_case_before_inventory_and_natural_language(tmp_path: Path):
    valid = json.loads(PLAN_FILE.read_text(encoding="utf-8"))
    valid["stages"][4]["prerequisites"] = ["K0.P0"]
    file = tmp_path / "plan.json"
    file.write_text(json.dumps(valid), encoding="utf-8")
    with pytest.raises(ValueError, match="prerequisites"):
        load_plan(file)
    valid["stages"][4]["prerequisites"] = ["K0.P2B"]
    valid["stages"][0]["input_mode"] = "english_question_answer"
    file.write_text(json.dumps(valid), encoding="utf-8")
    with pytest.raises(ValueError, match="premature"):
        load_plan(file)
    valid["stages"][0]["input_mode"] = "raw_byte_continuation"
    valid["stages"][1]["implemented"] = True
    file.write_text(json.dumps(valid), encoding="utf-8")
    with pytest.raises(ValueError, match="only the primitive"):
        load_plan(file)
