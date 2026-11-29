"""Read-only calibration of held-out superfamily exam forms.

Preregistered in research/WEIGHT_SPACE_PROGRAMMING_PLAN.md (Exam correction).
Fixed form set and fixed selection rule; no mapping is changed and no edit is made.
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
from category_relation_lesson import DEV_NONCE, SUPERFAMILY, detailed_exam, make_doc
import evaluate_auxiliary_candidates as evaluator

EXPECTED_WEIGHTS = 'c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990'
CONTROL = 'mammal'
SELECTED = 'reptile'
DIAGNOSTICS = ('fish', 'insect')
CATEGORIES = (CONTROL, SELECTED) + DIAGNOSTICS
CONTROL_BAR = 0.90
DIAGNOSTIC_BAR = 0.55
PARENTS = ('wun', 'tor', 'mek', 'zal')

FORMS = {
    'F1': {
        'trained': '{s} is a {c}. Is {s} in the {q} group?',
        'held': '{s} is classified as a {c}. Is {s} classified in the {q} group?',
    },
    'F2': {
        'trained': '{s} is a young {p}. The {p} is a {c}. Is {s} in the {q} group?',
        'held': '{s} is a type of {p}. The {p} is classified as a {c}. Is {s} in the {q} group?',
    },
    'F3': {
        'trained': '{s} is a {c}. Does {s} belong to the {q} group?',
        'held': '{s} is classified as a {c}. Does {s} belong to the {q} group?',
    },
    'F4': {
        'trained': '{s} is a young {p}. The {p} is a {c}. The {c} is in the {surf} group. Is {s} in the {q} group?',
        'held': '{s} is a type of {p}. The {p} is classified as a {c}. The {c} belongs to the {surf} group. Is {s} in the {q} group?',
    },
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_rows(category: str, template: str, variant: str) -> list[dict]:
    """Balanced yes/no superfamily questions; answer word never appears in the prompt."""
    superfamily = SUPERFAMILY[category]
    alternatives = sorted(name for name in set(SUPERFAMILY.values()) if name != superfamily)
    rows = []
    for index, entity in enumerate(DEV_NONCE):
        parent = PARENTS[index % len(PARENTS)]
        for answer, asked in (('yes', superfamily),
                              ('no', alternatives[index % len(alternatives)])):
            prompt = template.format(s=entity, p=parent, c=category, q=asked, surf=superfamily)
            rows.append(make_doc(f'wsp-cal-{category}-{variant}-{len(rows):04d}',
                                 f'{prompt}\n{answer}.', 'development',
                                 f'wsp-cal:{category}:{variant}:v1'))
    return rows


def write_artifact(payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'output/weight-space-calibration' / f'{stamp}-{uuid.uuid4().hex[:12]}'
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

    scores = {}
    for name, variants in FORMS.items():
        scores[name] = {}
        for variant, template in variants.items():
            for category in CATEGORIES:
                exam = detailed_exam(model, tokenizer,
                                     calibration_rows(category, template, variant))
                scores[name][f'{category}:{variant}'] = {
                    'exact': exam['exact_accuracy'], 'yes_recall': exam['yes_recall'],
                    'no_recall': exam['no_recall']}
            print(f"{name} {variant} control={scores[name][CONTROL + ':' + variant]['exact']} "
                  f"selected={scores[name][SELECTED + ':' + variant]['exact']}", flush=True)

    candidates = []
    for name in FORMS:
        held = scores[name][f'{CONTROL}:held']['exact']
        trained = scores[name][f'{CONTROL}:trained']['exact']
        diagnostics = [scores[name][f'{c}:held']['exact'] for c in DIAGNOSTICS]
        eligible = held >= CONTROL_BAR and max(diagnostics) <= DIAGNOSTIC_BAR
        candidates.append({'form': name, 'control_held': held, 'control_trained': trained,
                           'diagnostics_max': max(diagnostics), 'eligible': eligible,
                           'gap': round(abs(held - trained), 4)})
    eligible = [c for c in candidates if c['eligible']]
    selected = min(eligible, key=lambda c: (c['gap'], c['form'])) if eligible else None
    result = {
        'schema': 'weight-space-exam-calibration-v1',
        'accepted_weights': ledger['weights_sha256'],
        'checkpoint_file_sha256': file_sha256(path), 'tokenizer_sha256': tokenizer.sha256,
        'control': CONTROL, 'selected_mapping': SELECTED, 'diagnostics': list(DIAGNOSTICS),
        'control_bar': CONTROL_BAR, 'diagnostic_bar': DIAGNOSTIC_BAR,
        'selection_fixed_before_run': True,
        'scores': scores, 'candidates': candidates, 'selected_form': selected,
        'dependency_sha256': {n: file_sha256(ROOT / 'scripts' / (n + '.py')) for n in
                              ('weight_space_exam_calibration', 'category_relation_lesson',
                               'evaluate_auxiliary_candidates')},
    }
    target = write_artifact(result)
    print(f'result={target}', flush=True)
    print('selected_form=' + (selected['form'] if selected else 'NONE'), flush=True)
    print('edit=NOT_PERMITTED_calibration_only', flush=True)


if __name__ == '__main__':
    main()
