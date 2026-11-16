"""Score an immutable dialogue candidate against its frozen catalogs."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.data.documents import load_documents
from mentra.evaluation.academy import (
    compare_retention_reports,
    evaluate_probes,
    load_adaptive_probes,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / sys.argv[1]
CATALOG = ROOT / sys.argv[2]
CONCEPTS = ('mentra_identity', 'teacher_emphasis_interaction')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def categories(items: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for row in items:
        metric = out.setdefault(row['category'], {'category': row['category'], 'hits': 0, 'total': 0})
        metric['total'] += 1
        metric['hits'] += int(row['answer_and_terminated'])
    for metric in out.values():
        metric['accuracy'] = round(metric['hits'] / metric['total'], 3)
    return dict(sorted(out.items()))


def main() -> None:
    contract = json.loads((RUN / 'lesson-contract.json').read_text(encoding='utf-8'))
    report = json.loads((RUN / 'continuation-report.json').read_text(encoding='utf-8'))
    pre = json.loads((CATALOG / 'PREREGISTRATION.json').read_text(encoding='utf-8'))
    candidate_path = Path(report['checkpoint'])
    parent_contract = contract['parent']

    parent = load(parent_contract['checkpoint'], expected_sha256=parent_contract['checkpoint_sha256'])
    child = load(candidate_path)
    if child['weights_sha256'] == parent['weights_sha256']:
        raise ValueError('candidate did not change the accepted weights')
    tokenizer = tokenizer_from_state(child)
    if tokenizer.sha256 != parent['tokenizer_sha256']:
        raise ValueError('tokenizer lineage changed')

    records = load_documents(CATALOG / 'documents.jsonl')
    if sha(CATALOG / 'documents.jsonl') != pre['corpus_sha256']:
        raise ValueError('corpus changed after pre-registration')
    transfer = load_adaptive_probes(CATALOG / 'transfer-examination.jsonl', pre['transfer_sha256'],
                                    records, tokenizer, probe_type='transfer', concept_ids=CONCEPTS)
    retention = load_adaptive_probes(CATALOG / 'retention-examination.jsonl', pre['retention_sha256'],
                                     records, tokenizer, probe_type='retention', concept_ids=('letters',))
    parent_model, child_model = restore_model(parent), restore_model(child)
    p_transfer = evaluate_probes(parent_model, tokenizer, transfer, pre['transfer_sha256'], max_new_tokens=8)
    c_transfer = evaluate_probes(child_model, tokenizer, transfer, pre['transfer_sha256'], max_new_tokens=8)
    p_retention = evaluate_probes(parent_model, tokenizer, retention, pre['retention_sha256'], max_new_tokens=8)
    c_retention = evaluate_probes(child_model, tokenizer, retention, pre['retention_sha256'], max_new_tokens=8)

    gate = pre['acceptance']
    threshold = gate['minimum_exact_and_terminated_accuracy_per_category']
    per_category = categories(c_transfer['items'])
    transfer_passed = all(
        m['total'] >= gate['minimum_items_per_category'] and m['accuracy'] >= threshold
        for m in per_category.values()
    )
    identity_passed = per_category['identity']['accuracy'] >= threshold
    retention_result = compare_retention_reports(
        p_retention, c_retention, minimum_accuracy=threshold,
        minimum_items_per_category=gate['minimum_items_per_category'],
    )
    ledger = report['decision']
    summary = {
        'schema': 'mentra-v2-dialogue-assessment-v1',
        'scope': 'development-only; narrow text behavior, no curriculum mastery claim',
        'lesson_id': contract['lesson_id'],
        'lineage': {
            'parent_checkpoint_sha256': parent_contract['checkpoint_sha256'],
            'parent_weights_sha256': parent_contract['weights_sha256'],
            'candidate_checkpoint_sha256': sha(candidate_path),
            'candidate_weights_sha256': child['weights_sha256'],
            'parent_sha256': child['parent']['sha256'],
            'ledger_status': ledger['status'], 'ledger_reasons': ledger['reasons'],
            'steps': child['step'], 'new_presented': report['new_presented'],
            'replay_presented': report['replay_presented'], 'elapsed_seconds': report['elapsed_seconds'],
        },
        'transfer': {
            'catalog_sha256': pre['transfer_sha256'],
            'parent_exact_and_terminated': round(p_transfer['answer_and_terminated_accuracy'], 3),
            'candidate_exact_and_terminated': round(c_transfer['answer_and_terminated_accuracy'], 3),
            'candidate_per_category': per_category,
            'category_gate_passed': transfer_passed,
            'identity_gate_passed': identity_passed,
        },
        'retention': {
            'catalog_sha256': pre['retention_sha256'],
            'parent_exact_and_terminated': round(p_retention['answer_and_terminated_accuracy'], 3),
            'candidate_exact_and_terminated': round(c_retention['answer_and_terminated_accuracy'], 3),
            'comparison': retention_result,
        },
        'raw': {'transfer': c_transfer['items'], 'retention': c_retention['items']},
    }
    passed = ledger['status'] == 'accepted_development' and transfer_passed and identity_passed
    summary['verdict'] = {
        'native_gate_passed': ledger['status'] == 'accepted_development',
        'transfer_gate_passed': transfer_passed,
        'identity_gate_passed': identity_passed,
        'retention': retention_result['status'],
        'claim': 'behavioral_gates_passed' if passed else 'behavioral_gates_failed',
    }
    out = RUN / 'assessment.json'
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')
    print(json.dumps({
        'assessment': str(out.relative_to(ROOT)), 'assessment_sha256': sha(out),
        'parent_transfer': summary['transfer']['parent_exact_and_terminated'],
        'candidate_transfer': summary['transfer']['candidate_exact_and_terminated'],
        'per_category': per_category, 'identity_gate_passed': identity_passed,
        'retention_status': retention_result['status'], 'claim': summary['verdict']['claim'],
    }, indent=2))


if __name__ == '__main__':
    main()
