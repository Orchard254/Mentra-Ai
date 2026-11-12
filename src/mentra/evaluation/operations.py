"""Batched greedy exact-response scoring; an answer must terminate with newline."""
from collections import defaultdict

import torch


@torch.no_grad()
def score_operations(model, records, max_bytes=5):
    grouped = defaultdict(list)
    for record in records:
        grouped[len(record.prompt.encode())].append(record)
    correct = 0
    per_answer = defaultdict(lambda: {'correct': 0, 'total': 0})
    failures = []
    was_training = model.training
    model.eval()
    try:
        for group in grouped.values():
            for start in range(0, len(group), 128):
                batch = group[start:start + 128]
                if len(batch[0].prompt.encode()) + max_bytes > model.cfg.context_size:
                    raise ValueError('response would exceed context')
                tokens = torch.tensor([list(r.prompt.encode()) for r in batch], dtype=torch.long)
                outputs = [[] for _ in batch]
                done = [False] * len(batch)
                for _ in range(max_bytes):
                    logits, _ = model(tokens)
                    following = logits[:, -1].argmax(-1)
                    for i, byte in enumerate(following.tolist()):
                        if not done[i]:
                            if byte == 10:
                                done[i] = True
                            else:
                                outputs[i].append(byte)
                    tokens = torch.cat((tokens, following[:, None]), dim=1)
                    if all(done):
                        break
                for r, output, stopped in zip(batch, outputs, done):
                    answer = bytes(output).decode('utf-8', errors='replace')
                    ok = stopped and answer == r.answer
                    correct += int(ok)
                    per_answer[r.answer]['correct'] += int(ok)
                    per_answer[r.answer]['total'] += 1
                    if not ok and len(failures) < 12:
                        failures.append({'prompt': r.prompt, 'expected': r.answer,
                                         'actual': answer, 'terminated': stopped})
    finally:
        model.train(was_training)
    return {'correct': correct, 'total': len(records), 'accuracy': correct / len(records),
            'per_answer': dict(per_answer), 'failures': failures}


def qualifies(name, score):
    threshold = 1.0 if name in ('engine', 'copy_symbol') else 0.95
    if score['accuracy'] < threshold:
        return False
    if name in {'same', 'symbol', 'position1', 'position2', 'position3', 'combine'}:
        return all(score['per_answer'].get(label, {}).get('total', 0) > 0 and
                   score['per_answer'][label]['correct'] / score['per_answer'][label]['total'] >= 0.95
                   for label in ('0', '1'))
    return True
