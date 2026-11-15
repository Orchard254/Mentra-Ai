"""Materials-first release scope validation; does not train a model."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "data/curricula/academy_materials_v1"

def test_materials_scope_and_dependencies():
    scope = json.loads((BASE / "scope.json").read_text(encoding="utf-8"))
    units = [json.loads(x) for x in (BASE / "units.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert scope["competencies"] == len(units) == 53
    assert scope["ready_for_lessons"] is False and scope["training_enabled"] is False
    known = set()
    for row in units:
        assert row["id"] not in known and row["training_enabled"] is False
        assert set(row["prerequisites"]).issubset(known)
        known.add(row["id"])
    assert {x["stage"] for x in units} == {"F1", "F2", "F3", "F4", "K0", "K1", "K2", "P1", "P2", "P3"}
