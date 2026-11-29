"""Read-only baseline and localization input for weight-space programming.

Preregistered in research/WEIGHT_SPACE_PROGRAMMING_PLAN.md. The candidate mapping
(reptile -> animal) is fixed HERE, before any measurement. No edit, no training,
no candidate checkpoint and no ledger write.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from mentra.artifacts.language import load, tokenizer_from_state
from mentra.modeling.language import LanguageConfig, LanguageModel
from category_relation_lesson import (DEV_NONCE, EXAM_SEED, HELD_OUT_FORMS, SUPERFAMILY,
                                       TRAIN_FORMS, detailed_exam, make_doc)
import auxiliary_binding_trainer as trainer
import evaluate_auxiliary_candidates as evaluator

SELECTED = 'reptile'           # fixed before any measurement
CONTROL = 'mammal'             # known mapping, validates the exam format
DIAGNOSTICS = ('fish', 'insect')
EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
CHANCE_BAR = 0.55              # preregistered screen: selected mapping must be <= this


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mapping_rows(category: str, forms, split: str) -> list[dict]:
    """Balanced yes/no superfamily questions on development-only names."""
    superfamily = SUPERFAMILY[category]
    alternatives = sorted(name for name in set(SUPERFAMILY.values()) if name != superfamily)
    rows = []
    usable = [form for form in forms if '{p}' not in form[0]]
    for index, entity in enumerate(DEV_NONCE):
        statement = usable[index % len(usable)][0].format(s=entity, c=category)
        for answer, asked in (('yes', superfamily),
                              ('no', alternatives[index % len(alternatives)])):
            text = f"{statement} Is {entity} in the {asked} group?\n{answer}."
            rows.append(make_doc(f'wsp-{category}-{split}-{len(rows):04d}', text, split,
                                 f'wsp:{category}:{split}:v1'))
    return rows


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/weight-space-baseline' / f'{stamp}-{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    temporary = out / 'result.json.tmp'
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    target = out / 'result.json'
    os.replace(temporary, target)
    return target


def main() -> None:
    ledger = json.loads((ROOT / 'output/academy/ledger/accepted.json').read_text())
    if ledger['weights_sha256'] != EXPECTED_WEIGHTS:
        raise AssertionError('ledger weights mismatch')
    path = Path(ledger['checkpoint'])
    if not path.is_absolute():
        path = ROOT / path
    if file_sha256(path) != ledger['checkpoint_sha256']:
        raise AssertionError('checkpoint file SHA mismatch')
    state = load(path, expected_sha256=ledger['checkpoint_sha256'])
    tokenizer = tokenizer_from_state(state)
    model = LanguageModel(LanguageConfig(**state['config']))
    model.load_state_dict(state['model'], strict=True)
    model.eval()

    prior = {name: detailed_exam(model, tokenizer, rows)['exact_accuracy']
             for name, rows in evaluator.build_prior_exams().items()}
    mappings = {}
    for category in (CONTROL, SELECTED) + DIAGNOSTICS:
        mappings[category] = {
            'trained_phrasings': detailed_exam(
                model, tokenizer, mapping_rows(category, TRAIN_FORMS, 'development')),
            'held_phrasings': detailed_exam(
                model, tokenizer, mapping_rows(category, HELD_OUT_FORMS, 'development')),
        }
        for label, exam in mappings[category].items():
            print(f'{category} {label} exact={exam["exact_accuracy"]} '
                  f'yes_recall={exam["yes_recall"]} no_recall={exam["no_recall"]}', flush=True)

    selected = mappings[SELECTED]
    screen = max(selected['trained_phrasings']['exact_accuracy'],
                 selected['held_phrasings']['exact_accuracy']) <= CHANCE_BAR
    result = {
        'schema': 'weight-space-baseline-v1',
        'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path),
        'tokenizer_sha256': tokenizer.sha256,
        'selected_mapping': {'category': SELECTED, 'superfamily': SUPERFAMILY[SELECTED]},
        'selection_fixed_before_run': True,
        'chance_screen': CHANCE_BAR, 'screen_passed': screen,
        'entities': DEV_NONCE, 'prior_skills': prior, 'mappings': mappings,
        'dependency_sha256': {name: file_sha256(ROOT / 'scripts' / (name + '.py')) for name in
                              ('weight_space_baseline', 'category_relation_lesson',
                               'evaluate_auxiliary_candidates')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print(f'prior_min={min(prior.values())}', flush=True)
    print(f'selected_screen_passed={screen}', flush=True)
    print('edit=NOT_PERMITTED_baseline_only', flush=True)


if __name__ == '__main__':
    main()
