"""Re-derive rebuild gate verdicts from preserved weights (no re-training).

Used once after a Path-serialization crash in report writing (see REBUILD.md).
No gradient/optimizer/step is constructed; weights_only=True strict load;
fingerprints compared. Costs that cannot be re-verified are reported as
unavailable instead of estimated.
"""
import json

import torch

import run as B
from mentra.artifacts.checkpoints import file_sha256, load_checkpoint, model_from_checkpoint
from mentra.training.lessons import weight_digest
from mentra.training.trainer import _save_json
from mentra.evaluation.operations import score_operations


def main():
    ls = B.lessons()
    base = json.loads((B.OUT / 'baseline.json').read_text())['scores']
    boundary = dict(base)
    stages = []
    for target in ('position1', 'position2'):
        path = B.OUT / f'{target}-candidate.pt'
        fail = B.fail_closed(path)
        parent = load_checkpoint(fail)
        model = model_from_checkpoint(parent, torch.device('cpu'))
        inherited = weight_digest(model)
        internal = parent['foundation']['final_weights_sha256']
        if inherited != internal:
            raise ValueError(f'{target}: internal weights fingerprint mismatch')
        current = score_operations(model, ls[target].validation)
        previous = [ls[n] for n in B.ORDER if n != target]
        retention = {p.name: score_operations(model, p.validation) for p in previous}
        passed = B.stage_gate(target, current, previous, boundary, retention)
        progress = json.loads((B.OUT / f'{target}-progress.json').read_text())['history']
        best = max(range(len(progress)), key=lambda i: (
            tuple(progress[i]['selection_key'])))
        rec = {'lesson': target, 'passed': passed,
               'parent_sha256': parent['foundation']['parent_sha256'],
               'parent_weights_sha256': parent['foundation']['initial_weights_sha256'],
               'candidate_sha256': file_sha256(fail),
               'final_weights_sha256': inherited,
               'expected_internal_sha256': internal,
               'weight_fingerprint_match': inherited == internal,
               'validation': current,
               'retention': retention,
               'boundary_before': {k: {'accuracy': v['accuracy']} for k, v in boundary.items()},
               'selected_step_estimate': progress[best]['step'],
               'selected_training_loss_estimate': progress[best]['answer_loss'],
               'optimizer_steps_executed': progress[-1]['step'],
               'answer_tokens_trained': 'unavailable (not flushed before crash; not re-derived)',
               'presentations': {'new': progress[-1]['step'] * 16, 'replay': progress[-1]['step'] * 16},
               'confirmation_opened': False}
        stages.append(rec)
        print(json.dumps({'stage': target, 'passed': passed, 'accuracy': current['accuracy'],
                          'weights_match': inherited == internal}))
        if passed:
            boundary[target] = current
    _save_json({'results': stages, 'confirmation_opened': False,
                'recovery_note': 'report reconstructed after serialization crash; no weights reset; fingerprints re-verified',
                'final_head': str(B.OUT / 'position1-candidate.pt')},
               B.OUT / 'rebuild-report.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
