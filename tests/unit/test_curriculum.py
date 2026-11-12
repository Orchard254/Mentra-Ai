"""Prerequisite governance: copying, equality, composition and language are different skills."""
import json
from pathlib import Path

import pytest

from mentra.curriculum.planner import EXPECTED, PLAN_FILE, load_plan, require_teachable, stage_status


def test_no_assumed_english_and_no_auto_promotion():
    plan = load_plan()
    assert [x["id"] for x in plan["stages"]] == list(EXPECTED)
    assert plan["stages"][0]["input_mode"] == "raw_byte_continuation"
    assert not plan["stages"][0]["prerequisites"]
    assert plan["stages"][1]["input_mode"] == "compact_pair_relation"
    assert plan["stages"][1]["research_only"] is True
    assert [x["stage"] for x in stage_status() if x["can_start_without_accepted_parent"]] == ["K0.P0"]
    assert next(x for x in stage_status() if x["stage"] == "K0.P1")["implementation"] == "research_only_trial"
    assert all(x["mastered"] is False for x in stage_status())
    require_teachable("K0.P0")
    for stage in list(EXPECTED)[1:]:
        with pytest.raises(ValueError, match="prerequisite"):
            require_teachable(stage)
    with pytest.raises(ValueError, match="unknown"):
        require_teachable("K9")


def test_plan_rejects_skipped_equality_premature_case_and_natural_language(tmp_path: Path):
    original = json.loads(PLAN_FILE.read_text(encoding="utf-8"))
    file = tmp_path / "plan.json"

    invalid = json.loads(json.dumps(original))
    invalid["stages"][7]["prerequisites"] = ["K0.P0"]  # case before alphabet/order/cardinality
    file.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="prerequisites"):
        load_plan(file)

    invalid = json.loads(json.dumps(original))
    invalid["stages"][0]["input_mode"] = "english_question_answer"
    file.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="premature"):
        load_plan(file)

    invalid = json.loads(json.dumps(original))
    invalid["stages"][2]["implemented"] = True  # JOIN before protected equality graduation
    file.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="only P0 candidate"):
        load_plan(file)

    invalid = json.loads(json.dumps(original))
    invalid["stages"][1]["research_only"] = False
    file.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="research-only"):
        load_plan(file)
