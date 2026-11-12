"""Read-only PUBLIC diagnostics; never used as a protected promotion exam."""
import json
import random
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import file_sha256, load_checkpoint, model_from_checkpoint
from mentra.data.foundations import Row
from mentra.evaluation.operations import score_operations
from mentra.training.lessons import weight_digest


def public_groups():
    rng = random.Random(5819)
    alphabet = 'ABCDEFGHIJKLMNOP'
    groups = {}
    for length in (1, 2, 3):
        count = 16 if length == 1 else 128
        anchors = list(alphabet) if length == 1 else rng.sample(
            [''.join(x) for x in __import__('itertools').product(alphabet, repeat=length)], count)
        groups[f'{length}/equal'] = tuple(Row(f'SAME {a} {a}=', '1') for a in anchors)
        for position in range(length):
            pairs = []
            for a in anchors:
                b = list(a)
                b[position] = rng.choice([c for c in alphabet if c != a[position]])
                b = ''.join(b)
                assert sum(x != y for x, y in zip(a, b)) == 1
                pairs.append(Row(f'SAME {a} {b}=', '0'))
            groups[f'{length}/different_{position}'] = tuple(pairs)
        if length > 1:
            pairs = []
            for a in anchors:
                b = ''.join(rng.choice([c for c in alphabet if c != char]) for char in a)
                pairs.append(Row(f'SAME {a} {b}=', '0'))
            groups[f'{length}/different_all'] = tuple(pairs)
    return groups


def diagnose(root):
    groups = public_groups()
    models = {
        'copy_parent': ('foundations-reproduction/copy_sequence-candidate.pt', None),
        'two_symbol_candidate': ('foundations-reproduction/same-candidate.pt', 'foundations-reproduction/same-train.jsonl'),
        'three_symbol_candidate': ('comparison-repair/candidate.pt', 'comparison-repair/train.jsonl'),
    }
    report = {'scope': 'public adaptive diagnostics; no training, no promotion', 'models': {}}
    torch.set_num_threads(2)
    for name, (checkpoint, training) in models.items():
        path = root / checkpoint
        model = model_from_checkpoint(load_checkpoint(path), torch.device('cpu'))
        before = weight_digest(model)
        seen = set() if training is None else {
            json.loads(line)['prompt'] for line in (root / training).read_text().splitlines()}
        observed = {}
        for group, records in groups.items():
            score = score_operations(model, records)
            novel = tuple(r for r in records if r.prompt not in seen)
            observed[group] = {'correct': score['correct'], 'total': score['total'],
                               'accuracy': score['accuracy'], 'seen_in_same_training': len(records)-len(novel),
                               'novel_accuracy': score_operations(model, novel)['accuracy'] if novel else None}
        assert before == weight_digest(model)
        report['models'][name] = {'checkpoint_sha256': file_sha256(path),
                                 'weights_unchanged': True, 'groups': observed}
    return report


if __name__ == '__main__':
    result = diagnose(Path('output'))
    Path('research/comparison-repair/public-diagnostics.json').write_text(json.dumps(result, indent=2)+'\n')
    for model, data in result['models'].items():
        print(model, {k: round(v['accuracy'], 4) for k, v in data['groups'].items()})
