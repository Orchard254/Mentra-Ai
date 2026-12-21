"""Token-weighted, read-only native V2 development metrics."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..data.documents import Windows
from ..modeling.language import LanguageModel


@torch.no_grad()
def next_token_metrics(model: LanguageModel, data: Windows, *, max_rows: int | None = 256) -> dict:
    total_loss, count, row_count = 0.0, 0, 0
    phase_sums = [0.0] * 6
    phase_counts = [0] * 6
    inputs, targets = data.inputs, data.targets
    phase_ids = data.phase_ids
    scope = 'public development, not sealed qualification'
    if max_rows is not None:
        if max_rows < 1:
            raise ValueError('evaluation sample must be positive')
        if len(inputs) > max_rows:
            index = torch.linspace(0, len(inputs) - 1, max_rows, dtype=torch.long)
            inputs, targets = inputs[index], targets[index]
            if phase_ids is not None:
                phase_ids = phase_ids[index]
            scope += '; bounded deterministic row sample'
    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    try:
        for index, (x, y) in enumerate(zip(inputs, targets)):
            x = x.to(device)
            y = y.to(device)
            labels = phase_ids[index].to(device) if phase_ids is not None else None
            if device.type == "cuda":
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits, _ = model(x[None])
            else:
                logits, _ = model(x[None])
            supervised = y != 0
            token_count = int(supervised.sum())
            if not token_count:
                continue
            count += token_count
            if labels is not None and bool((labels >= 0).any()):
                row_losses = []
                for phase in range(6):
                    mask = (labels == phase) & supervised
                    if not bool(mask.any()):
                        raise ValueError(f'development reasoning row {index} lacks phase {phase}')
                    value = F.cross_entropy(logits[0, mask].float(), y[mask])
                    phase_sums[phase] += float(value)
                    phase_counts[phase] += 1
                    row_losses.append(value)
                total_loss += float(torch.stack(row_losses).mean())
            else:
                value = F.cross_entropy(logits[0, supervised].float(), y[supervised])
                total_loss += float(value) * token_count
            row_count += 1
    finally:
        model.train(was_training)
    if not count or not row_count:
        raise ValueError('no evaluation labels')
    phase_balanced = bool(phase_ids is not None and any(phase_counts))
    if phase_balanced:
        if any(value == 0 for value in phase_counts):
            raise ValueError('development set does not cover all six reasoning phases')
        phase_losses = {f'phase_{index + 1}': phase_sums[index] / phase_counts[index]
                        for index in range(6)}
        loss = sum(phase_losses.values()) / 6
        scope += '; six-phase losses equally weighted'
    else:
        phase_losses = {}
        loss = total_loss / count
    return {'loss': loss, 'perplexity': math.exp(min(loss, 80)), 'tokens': count,
            'rows': row_count, 'phase_losses': phase_losses,
            'source_sha256': data.source_sha256, 'scope': scope}


def surface_metrics(text: str) -> dict:
    """Punctuation/repetition observations, never a grammaticality oracle."""
    import re
    from collections import Counter
    words = re.findall(r"\w+", text.casefold())
    grams = [text[i:i + 3] for i in range(max(0, len(text) - 2))]
    segments = [part.strip() for part in re.findall(r"[^.!?]+(?:[.!?]+|$)", text) if part.strip()]
    complete = sum(part[-1] in '.!?' for part in segments)
    return {'characters': len(text), 'words': len(words),
            'word_repetition': sum(n - 1 for n in Counter(words).values()) / max(1, len(words)),
            'character_trigram_repetition': sum(n - 1 for n in Counter(grams).values()) / max(1, len(grams)),
            'complete_sentence_rate': complete / max(1, len(segments)),
            'sentence_rate_scope': 'terminal punctuation heuristic only, not syntax or grammar',
            'utf8_replacements': text.count('\ufffd')}


def assess(checkpoint, records: list[dict], *, stage: str, prompts: list[str],
           max_new_tokens: int = 40, seed: int = 42, greedy: bool = True, parent_checkpoint=None) -> dict:
    """Stage-appropriate public development report with unedited native samples."""
    from pathlib import Path

    from ..artifacts.checkpoints import file_sha256
    from ..artifacts.language import load, restore_model, tokenizer_from_state
    from ..data.documents import STAGES, select, windows
    from ..inference.language import sample
    if stage not in STAGES or not prompts or len(prompts) > 20 or not 0 <= max_new_tokens <= 512:
        raise ValueError('invalid evaluation stage or sampling budget')
    state = load(checkpoint)
    exposed_rank = max(STAGES.index(s) for s in state.get('curriculum_exposure', state['protocol']['stages']))
    if STAGES.index(stage) > exposed_rank:
        raise ValueError('requested stage exceeds recorded teaching exposure; do not impose an advanced exam')
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    forbidden = {row[1] for row in state['sources']['receipts'] if row[2] == 'train'} | {s[1] for s in tokenizer.sources}
    metrics = {}
    for subject in STAGES[:STAGES.index(stage) + 1]:
        development = select(records, 'development', (subject,))
        if not development or any(d['sha256'] in forbidden for d in development):
            raise ValueError('missing heldout coverage or training/tokenizer source contamination')
        metrics[subject] = next_token_metrics(model, windows(development, tokenizer,
                                          state['protocol']['sequence_length'], split='development'))
    samples = [sample(model, tokenizer, prompt, max_new_tokens=max_new_tokens, seed=seed + index, greedy=greedy)
               for index, prompt in enumerate(prompts)]
    for item in samples:
        item['surface_metrics'] = surface_metrics(item['continuation'])
        item['human_review'] = {'grammar': None, 'completeness': None, 'coherence': None, 'topic_adherence': None}
    retention = {}
    baseline_status = 'root_has_no_parent'
    if state['parent']:
        parent_path = Path(parent_checkpoint or state['parent']['path'])
        baseline_status = 'missing_parent_artifact'
        if parent_path.is_file():
            parent = load(parent_path, expected_sha256=state['parent']['sha256'])
            if parent['tokenizer_sha256'] != tokenizer.sha256 or parent['config'] != state['config']:
                raise ValueError('retention parent architecture/tokenizer mismatch')
            prior = restore_model(parent)
            prior_rank = max(STAGES.index(s) for s in parent['protocol']['stages'])
            for subject in STAGES[:min(prior_rank, STAGES.index(stage)) + 1]:
                data = windows(select(records, 'development', (subject,)), tokenizer,
                               state['protocol']['sequence_length'], split='development')
                before = next_token_metrics(prior, data)
                retention[subject] = {'before': before, 'after': metrics[subject],
                                      'loss_change': metrics[subject]['loss'] - before['loss']}
            baseline_status = 'verified_parent'
    return {'schema': 'mentra-v2-development-report', 'stage': stage, 'profile': state['config']['profile'],
            'checkpoint_sha256': file_sha256(checkpoint), 'weights_sha256': state['weights_sha256'],
            'tokenizer_sha256': tokenizer.sha256, 'tokenizer_diagnostics': tokenizer.statistics(), 'teaching_stages': state['protocol']['stages'],
            'heldout': metrics, 'samples': samples, 'retention': retention,
            'retention_baseline_status': baseline_status,
            'human_rubric': {'scale': '0 absent/incorrect, 1 partial, 2 clear; null means NOT REVIEWED',
                            'grammar': 'Is the syntax readable without repairing the output?',
                            'completeness': 'Does the thought finish rather than stop mid-sentence?',
                            'coherence': 'Do consecutive sentences agree and connect?',
                            'topic_adherence': 'Does the response address the supplied prompt/topic?'},
            'verdict': 'observations_only; no automatic grammar, mastery or official promotion',
            'limitations': ['public development, not sealed confirmation',
                            'repetition/punctuation are surface measures, not understanding',
                            'low loss or changed weights do not establish grammatical paragraphs']}
