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


def test_v2_foundation_starts_with_comparison_and_copying_is_optional():
    scope = json.loads((BASE / 'scope.json').read_text(encoding='utf-8'))
    units = [json.loads(x) for x in (BASE / 'units.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    optional = {f'F2-0{i}' for i in range(1, 5)}
    active = [u for u in units if u['id'] not in optional]
    assert scope['foundation_entry_lesson'] == units[0]['id'] == 'F3-01'
    assert units[0]['prerequisites'] == []
    assert scope['required_lesson_order'] == [u['id'] for u in active]
    assert scope['required_competencies'] == len(active) == 49
    assert scope['optional_competencies'] == len(optional) == 4
    assert set(scope['optional_lesson_ids']) == optional
    assert all(not (set(u['prerequisites']) & optional) for u in active)
    for name in ('units.jsonl', 'foundation_lessons.jsonl', 'foundation_guided_train.jsonl',
                 'foundation_independent_train.jsonl', 'foundation_public_development_no_answers.jsonl',
                 'foundation_literacy_contrastive_train_v1.jsonl'):
        records = [json.loads(x) for x in (BASE / name).read_text(encoding='utf-8').splitlines() if x.strip()]
        for record in records:
            if record.get('lesson_id', record.get('id')) in optional:
                assert record['curriculum_role'] == 'optional_text_skill'
                assert record['required_for_foundation'] is False
