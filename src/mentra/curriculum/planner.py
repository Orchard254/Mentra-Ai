"""Executable prerequisite-first Academy plan. No student gets mastery by declaration."""
from __future__ import annotations

import json
from pathlib import Path

PLAN_FILE = Path(__file__).resolve().parents[3] / "datasets/academy/foundation/lessons.json"
EXPECTED = {
    "K0.P0": (),
    "K0.P1": ("K0.P0",),
    "K0.P2A": ("K0.P1",),
    "K0.P2B": ("K0.P2A",),
    "K0.P3": ("K0.P2B",),
    "K1": ("K0.P3",),
}
RAW_STAGE = {"K0.P0", "K0.P1", "K0.P2A"}


def load_plan(path: str | Path = PLAN_FILE) -> dict:
    """Validate order, teaching assumptions, and known prerequisites fail closed."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema") != "mentra.academy-prerequisite-plan.v1":
        raise ValueError("unsupported Academy prerequisite plan schema")
    stages = plan.get("stages")
    if not isinstance(stages, list) or len(stages) != len(EXPECTED):
        raise ValueError("Academy plan must declare every required stage exactly once")
    if [item.get("id") for item in stages if isinstance(item, dict)] != list(EXPECTED):
        raise ValueError("Academy stages must follow the prerequisite order")
    for item in stages:
        name = item["id"]
        if tuple(item.get("prerequisites", ())) != EXPECTED[name]:
            raise ValueError(f"missing or reordered prerequisites for {name}")
        needed_mode = "raw_byte_continuation" if name in RAW_STAGE else "taught_symbolic_notation"
        if item.get("input_mode") != needed_mode:
            raise ValueError(f"premature natural language or unsupported input mode in {name}")
        if any(not isinstance(item.get(field), str) or not item[field].strip()
               for field in ("name", "goal", "proof")):
            raise ValueError(f"missing independently testable goal for {name}")
        if not isinstance(item.get("implemented"), bool):
            raise ValueError(f"missing implementation flag for {name}")
    if [x["id"] for x in stages if x["implemented"]] != ["K0.P0"]:
        raise ValueError("only the primitive K0.P0 candidate trainer is implemented")
    return plan


def stage_status() -> list[dict]:
    """Diagnostics about what exists, not a declaration of accepted knowledge."""
    return [{
        "stage": item["id"], "name": item["name"],
        "prerequisites": item["prerequisites"], "input_mode": item["input_mode"],
        "implementation": "candidate_only" if item["implemented"] else "not_implemented",
        "can_start_without_accepted_parent": item["id"] == "K0.P0",
        "mastered": False,
    } for item in load_plan()["stages"]]


def require_teachable(stage: str) -> None:
    """Until protected graduation and trusted parent lineage exist, only P0 can begin."""
    plan = load_plan()
    stages = {row["id"]: row for row in plan["stages"]}
    if stage not in stages:
        raise ValueError(f"unknown Academy stage: {stage}")
    if stage != "K0.P0":
        raise ValueError(
            f"{stage} is blocked: prerequisite {', '.join(stages[stage]['prerequisites'])} "
            "needs an independently accepted checkpoint and protected exam; "
            "do not infer mastery from encoding, copying, low loss or public diagnostics"
        )
