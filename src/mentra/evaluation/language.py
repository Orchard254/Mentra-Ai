"""Token-weighted, read-only native V2 development metrics."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..data.documents import Windows
from ..data.reasoning import PHASES
from ..modeling.language import LanguageModel


@torch.no_grad()
def next_token_metrics(model: LanguageModel, data: Windows, *, max_rows: int | None = 256) -> dict:
    total_loss, count, row_count = 0.0, 0, 0
    phase_sums = [0.0] * 6
    phase_counts = [0] * 6
    inputs, targets = data.inputs, data.targets
    phase_ids = data.phase_ids
    if phase_ids is not None:
        has_phase = (phase_ids >= 0).any(dim=1)
        if bool(has_phase.any()) and not bool(has_phase.all()):
            raise ValueError(
                'evaluation cannot mix phase-annotated reasoning rows with ordinary lesson rows; evaluate by stage'
            )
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
        phase_losses = {key: phase_sums[index] / phase_counts[index]
                        for index, (key, _) in enumerate(PHASES)}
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
           max_new_tokens: int | None = None, seed: int = 42, greedy: bool = True, parent_checkpoint=None) -> dict:
    """Stage-appropriate public development report with unedited native samples."""
    from pathlib import Path

    from ..artifacts.checkpoints import file_sha256
    from ..artifacts.language import load, restore_model, tokenizer_from_state
    from ..data.documents import STAGES, select, windows
    from ..inference.language import _sample_raw, sample_reasoning
    if (stage not in STAGES or not prompts or len(prompts) > 20 or
            (max_new_tokens is not None and (type(max_new_tokens) is not int or not 0 <= max_new_tokens <= 8192))):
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
    exposure = state.get('curriculum_exposure', state.get('protocol', {}).get('stages', ()))
    if 'reasoning' in exposure:
        samples = [sample_reasoning(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens,
            seed=seed + index, greedy=greedy,
        ) for index, prompt in enumerate(prompts)]
    else:
        sample_budget = 40 if max_new_tokens is None else max_new_tokens
        samples = [_sample_raw(
            model, tokenizer, prompt, max_new_tokens=sample_budget,
            seed=seed + index, greedy=greedy,
        ) for index, prompt in enumerate(prompts)]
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


def _reasoning_prompt_prefix(text: str) -> str:
    """Return the question plus canonical Phase 1 heading for sealed generation."""
    marker = f"{PHASES[0][1]}:\n"
    if marker not in text:
        raise ValueError("reasoning sample lacks the canonical first phase heading")
    return text.split(marker, 1)[0] + marker


def evaluate_sealed_reasoning(checkpoint: str, records: list[dict], tokenizer, *,
                              dataset_manifest_sha256: str,
                              max_generation_examples: int = 4,
                              max_new_tokens: int | None = None,
                              device: str = "cuda:0",
                              output_path: str | None = None,
                              ledger: str | None = None, freeze: dict | None = None) -> dict:
    """Post-candidate diagnostics on sealed six-phase records; never selects or accepts weights."""
    import re

    from ..artifacts.checkpoints import file_sha256
    from ..artifacts.language import atomic_json, load, restore_model
    from ..data.documents import windows
    from ..inference.language import sample_reasoning

    if (not re.fullmatch(r"[0-9a-f]{64}", dataset_manifest_sha256)
            or not records or any(row.get("split") != "sealed" for row in records)):
        raise ValueError("sealed reasoning evaluation requires hashed manifest identity and sealed-only records")
    if (max_generation_examples < 0 or
            (max_new_tokens is not None and (type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 8192))):
        raise ValueError("invalid sealed generation budget")
    state = load(checkpoint)
    if (state["config"].get("profile") != "student" or state["config"].get("context_size") != 8192
            or state["tokenizer_sha256"] != tokenizer.sha256):
        raise ValueError("sealed reasoning evaluation requires the canonical 8K student and its exact tokenizer")
    candidate_checkpoint_sha256 = file_sha256(checkpoint)
    from pathlib import Path

    from ..curriculum.planner import accepted
    from ..data.documents import source_digest
    from ..tokenization.bpe import digest
    plan = state["protocol"].get("reasoning_plan") or {}
    if (not ledger or not isinstance(freeze, dict) or not output_path or Path(output_path).exists()
            or plan.get("stage") not in ("full", "targeted")
            or plan.get("dataset_manifest_sha256") != dataset_manifest_sha256
            or plan.get("sealed_records_sha256") != source_digest(records)
            or freeze.get("candidate_checkpoint_sha256") != candidate_checkpoint_sha256
            or freeze.get("baseline_checkpoint_sha256") != plan.get("original_baseline_checkpoint_sha256")
            or freeze.get("sealed_records_sha256") != plan.get("sealed_records_sha256")
            or freeze.get("test_version") != plan.get("test_version")
            or freeze.get("plan_sha256") != digest(plan)
            or not isinstance(freeze.get("reviewed_by"), str) or not freeze["reviewed_by"].strip()):
        raise ValueError("sealed diagnostics require frozen accepted reasoning plan and fresh evidence path")
    head = accepted(ledger)
    if head["checkpoint_sha256"] != candidate_checkpoint_sha256 or not head.get("reasoning_comparison"):
        raise ValueError("sealed diagnostics require the accepted full reasoning candidate")
    forbidden = {row[1] for row in state["sources"]["receipts"] if row[2] == "train"} | {r[1] for r in tokenizer.sources}
    if any(row["sha256"] in forbidden for row in records):
        raise ValueError("sealed evaluation overlaps training receipts")
    model = restore_model(state)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA device is unavailable for sealed reasoning evaluation")
    model.to(target_device)
    data = windows(records, tokenizer, 8192, split="sealed")
    metrics = next_token_metrics(model, data, max_rows=None)

    per_domain = {}
    for domain in sorted({row.get("domain", "unknown") for row in records}):
        subset = [row for row in records if row.get("domain", "unknown") == domain]
        domain_data = windows(subset, tokenizer, 8192, split="sealed")
        per_domain[domain] = next_token_metrics(model, domain_data, max_rows=None)

    examples = []
    if max_generation_examples:
        selected = []
        seen_domains = set()
        for row in records:
            domain = row.get("domain", "unknown")
            if domain not in seen_domains:
                selected.append(row)
                seen_domains.add(domain)
            if len(selected) == max_generation_examples:
                break
        for row in selected:
            try:
                prompt = _reasoning_prompt_prefix(row["text"])
            except ValueError as error:
                raise ValueError(str(error) + ": " + row["id"]) from error
            question_prefix = "Question:\n"
            phase_suffix = f"\n\n{PHASES[0][1]}:\n"
            if not prompt.startswith(question_prefix) or not prompt.endswith(phase_suffix):
                raise ValueError("sealed reasoning prompt does not match the canonical prefix")
            question = prompt[len(question_prefix):-len(phase_suffix)]
            try:
                generation = sample_reasoning(model, tokenizer, question, max_new_tokens=max_new_tokens, greedy=True)
            except ValueError:
                generation = {"status": "format_or_context_failure", "final_output": None}
            examples.append({"record_id": row["id"], "domain": row.get("domain", "unknown"),
                             "generation": generation})

    report = {
        "schema": "mentra-native-sealed-reasoning-diagnostic-v1",
        "checkpoint_sha256": candidate_checkpoint_sha256,
        "weights_sha256": state["weights_sha256"],
        "tokenizer_sha256": tokenizer.sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "sealed_records": len(records),
        "loss": metrics["loss"],
        "per_phase_losses": metrics["phase_losses"],
        "per_domain": per_domain,
        "samples": examples,
        "selection_used": False,
        "hyperparameter_tuning_used": False,
        "acceptance_authority": False,
        "scope": "sealed diagnostic only; not used for training, checkpoint selection, tuning or automatic mastery acceptance",
    }
    if output_path is not None:
        atomic_json(report, output_path)
    return report


@torch.no_grad()
def document_metrics(model: LanguageModel, records: list[dict], tokenizer, length: int, *,
                     split: str, max_rows: int | None = 256, answer_masked: bool = False) -> dict:
    """Evaluate overall performance and domain losses on one deterministic sample."""
    from ..data.documents import answer_windows, windows

    if not records or any(row.get("split") != split for row in records):
        raise ValueError("document metrics require a non-empty, single-split source set")
    builder = answer_windows if answer_masked else windows
    data = builder(records, tokenizer, length, split=split)
    overall = next_token_metrics(model, data, max_rows=max_rows)
    selected = torch.arange(len(data.inputs))
    if max_rows is not None and len(selected) > max_rows:
        if max_rows < 1:
            raise ValueError("evaluation sample must be positive")
        selected = torch.linspace(0, len(selected) - 1, max_rows, dtype=torch.long)
    sampled_ids = [data.document_ids[int(index)] for index in selected]
    def domain_of(row: dict) -> str:
        value = row.get("domain")
        return value.strip() if isinstance(value, str) and value.strip() else "unknown"
    domains = {}
    for domain in sorted({domain_of(row) for row in records}):
        ids = {row["id"] for row in records if domain_of(row) == domain}
        positions = [index for index, identity in zip(selected.tolist(), sampled_ids) if identity in ids]
        if not positions:
            domains[domain] = {"loss": None, "rows": 0, "documents": 0, "scope": "not sampled"}
            continue
        index = torch.tensor(positions, dtype=torch.long)
        # Domain subsets use token-weighted loss; six-phase balance is
        # checked once on the complete DEVELOPMENT sample above.
        subset = Windows(
            data.inputs[index], data.targets[index],
            tuple(data.document_ids[value] for value in positions), data.source_sha256, None,
        )
        metrics = next_token_metrics(model, subset, max_rows=None)
        metrics["documents"] = len(set(subset.document_ids))
        domains[domain] = metrics
    return {"overall": overall, "per_domain": domains}
