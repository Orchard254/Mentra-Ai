"""Read-only neural task grading against authored heldout answers; no grammar engine."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
from torch.nn import functional as F

from ..artifacts.language import weights_digest
from ..inference.language import sample


def load_probes(path: str | Path, expected_sha256: str) -> list[dict]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('preregistered examination checksum mismatch')
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if not rows or len({r['id'] for r in rows}) != len(rows) or len({r['prompt'] for r in rows}) != len(rows):
        raise ValueError('missing/duplicate examination items')
    for row in rows:
        if row.get('split') != 'examination' or row['answer'] not in row['choices'] or len(set(row['choices'])) < 2:
            raise ValueError('invalid heldout task answer/choices')
    return rows


def assert_unseen(probes: list[dict], records: list[dict], tokenizer) -> None:
    texts = [' '.join(d['text'].casefold().split()) for d in records if d['split'] in {'train', 'development'}]
    # Fitting a vocabulary on a prompt would also undermine the unseen claim.
    pieces = [value.decode('utf-8', errors='ignore').casefold() for value in tokenizer.vocabulary[4:]]
    for probe in probes:
        prompt = ' '.join(probe['prompt'].casefold().split())
        if any(prompt in text for text in texts) or any(probe['prompt'].casefold() in part for part in pieces):
            raise ValueError('examination prompt appears in teaching or fitted vocabulary')


@torch.no_grad()
def completion_log_probability(model, tokenizer, prompt: str, answer: str) -> float:
    prefix = [1, *tokenizer.encode(prompt)]
    completion = tokenizer.encode(' ' + answer + '\n')
    prefix = prefix[-(model.cfg.context_size - len(completion) + 1):]
    ids = prefix + completion
    logits = model(torch.tensor([ids[:-1]], dtype=torch.long))[0][0]
    positions = torch.arange(len(prefix) - 1, len(ids) - 1)
    return float(F.log_softmax(logits[positions], dim=-1).gather(1, torch.tensor(completion)[:, None]).sum())


_ANSWER_PREFIX = re.compile(
    r'^\s*(?:worked answer|answer|a)\s*:\s*', re.IGNORECASE
)


def first_answer(text: str) -> str:
    """Extract the authored answer component, not merely the first word.

    Multi-token answers such as ``1 9 9`` must be compared as a component.
    A leading ``Worked answer:`` marker is teaching-format boilerplate and is
    removed before comparison; the raw continuation remains available in the
    report for exact-response scoring.
    """
    line = text.strip().split('\n', 1)[0]
    line = _ANSWER_PREFIX.sub('', line)
    return re.sub(r'\s+', ' ', line).strip('"\'.,:;!?()[]').casefold()


def evaluate_probes(model, tokenizer, probes: list[dict], probe_sha256: str,
                    *, max_new_tokens: int = 8) -> dict:
    was_training = model.training
    model.eval()
    items = []
    try:
        for probe in probes:
            output = sample(model, tokenizer, probe['prompt'], max_new_tokens=max_new_tokens, greedy=True)
            scores = {choice: completion_log_probability(model, tokenizer, probe['prompt'], choice)
                      for choice in probe['choices']}
            choice = max(scores, key=scores.get)
            expected = probe['answer'].casefold()
            extracted = first_answer(output['continuation'])
            distractors = [value for key, value in scores.items() if key != probe['answer']]
            margin = scores[probe['answer']] - max(distractors) if distractors else float('inf')
            items.append({
                **probe, 'output': output, 'first_answer': extracted,
                'correct': extracted == expected,
                'full_response_exact': output['continuation'].strip().casefold() == expected,
                'choice': choice, 'choice_correct': choice == probe['answer'],
                'choice_log_probabilities': scores,
                'correct_answer_logp_margin': margin,
            })
    finally:
        model.train(was_training)
    probe_types = {row.get('probe_type') for row in probes}
    probe_type = next(iter(probe_types)) if len(probe_types) == 1 else None
    return {'probe_sha256': probe_sha256, 'probe_type': probe_type, 'items': items, 'count': len(items),
            'first_answer_accuracy': sum(row['correct'] for row in items) / len(items),
            'full_response_exact_accuracy': sum(row['full_response_exact'] for row in items) / len(items),
            'choice_accuracy': sum(row['choice_correct'] for row in items) / len(items),
            'mean_correct_answer_logp_margin': sum(row['correct_answer_logp_margin'] for row in items) / len(items),
            'choice_scoring': 'logP(space + authored candidate + newline | separately encoded prompt); no EOS',
            'scope': 'raw model outputs; first-answer scoring does not certify complete grammatical responses'}


def practice_report(model, tokenizer, corpus, identities: tuple[str, ...], stage: str) -> dict:
    items = []
    for row in corpus.practice(identities, stage):
        output = sample(model, tokenizer, row['prompt'], max_new_tokens=16)
        def normalized(value: str) -> str:
            return re.sub(r'\s+', ' ', value).strip().casefold()

        items.append({**row, 'output': output, 'correct': normalized(output['continuation']) == normalized(row['answer']),
                      'grading_scope': 'exact authored reference only, not a general semantic error judgment'})
    return {'schema': 'mentra-academy-practice-v1', 'corpus_sha256': corpus.sha256, 'weights_sha256': weights_digest(model), 'split': 'train', 'items': items}



def load_adaptive_probes(
    path: str | Path,
    expected_sha256: str,
    records: list[dict],
    tokenizer,
    *,
    probe_type: str,
    concept_ids: tuple[str, ...],
) -> list[dict]:
    """Load hash-pinned sealed transfer/retention probes outside the teaching corpus."""
    if probe_type not in {"transfer", "retention"} or not concept_ids or len(set(concept_ids)) != len(concept_ids):
        raise ValueError("adaptive probes require a valid type and explicit unique concept scope")
    probes = load_probes(path, expected_sha256)
    source_families = {row[field] for row in records for field in ("family", "template_family")}
    if any(
        row.get("probe_type") != probe_type
        or row.get("concept_id") not in concept_ids
        or not isinstance(row.get("category"), str)
        or not row["category"].strip()
        or not isinstance(row.get("family"), str)
        or not isinstance(row.get("template_family"), str)
        or row["family"] in source_families
        or row["template_family"] in source_families
        for row in probes
    ):
        raise ValueError("probe type, concept, category or source family is outside the preregistered catalog scope")
    if set(row["concept_id"] for row in probes) != set(concept_ids):
        raise ValueError("every requested concept must have heldout probe coverage")
    assert_unseen(probes, records, tokenizer)
    return probes


def _probe_category_metrics(items: list[dict]) -> dict:
    categories = {}
    for row in items:
        category = row.get("category")
        concept_id = row.get("concept_id")
        if (not isinstance(category, str) or not category.strip()
            or not isinstance(concept_id, str) or not concept_id.strip()
            or not isinstance(row.get("full_response_exact"), bool)):
            raise ValueError("probe results require a concept, category and boolean correctness")
        key = f"{concept_id}:{category}"
        metric = categories.setdefault(key, {"concept_id": concept_id, "category": category, "correct": 0, "total": 0})
        metric["correct"] += int(row["full_response_exact"])
        metric["total"] += 1
    return categories


def score_transfer_report(
    report: dict,
    *,
    minimum_accuracy: float,
    minimum_items_per_category: int,
) -> dict:
    """Qualify unseen transfer only when every preregistered category meets its gate."""
    if (not 0.0 <= minimum_accuracy <= 1.0 or not isinstance(minimum_items_per_category, int)
        or isinstance(minimum_items_per_category, bool) or minimum_items_per_category < 1):
        raise ValueError("transfer policy requires a valid accuracy threshold and positive category size")
    items = report.get("items")
    if (report.get("probe_type") != "transfer" or not isinstance(items, list) or not items
        or not re.fullmatch(r"[0-9a-f]{64}", str(report.get("probe_sha256", "")))
        or len({row.get("id") for row in items}) != len(items)):
        raise ValueError("transfer report contains no uniquely identified, independently scored probes")
    categories = _probe_category_metrics(items)
    for category, metric in categories.items():
        metric["accuracy"] = metric["correct"] / metric["total"]
        metric["meets_minimum_items"] = metric["total"] >= minimum_items_per_category
        metric["meets_accuracy"] = metric["accuracy"] >= minimum_accuracy
        metric["passed"] = metric["meets_minimum_items"] and metric["meets_accuracy"]
    return {
        "probe_sha256": report.get("probe_sha256"),
        "probe_type": "transfer",
        "items": len(items),
        "categories": categories,
        "passed": all(row["passed"] for row in categories.values()),
        "scope": "unseen sealed probes; category-level gate; no training or checkpoint mutation",
    }


def compare_retention_reports(
    parent_report: dict,
    candidate_report: dict,
    *,
    minimum_accuracy: float,
    minimum_items_per_category: int,
) -> dict:
    """Measure retention only on skills the parent independently demonstrated."""
    if (not 0.0 <= minimum_accuracy <= 1.0 or not isinstance(minimum_items_per_category, int)
        or isinstance(minimum_items_per_category, bool) or minimum_items_per_category < 1):
        raise ValueError("retention policy requires a valid accuracy threshold and positive category size")
    parent_items = parent_report.get("items")
    candidate_items = candidate_report.get("items")
    if (parent_report.get("probe_type") != "retention" or candidate_report.get("probe_type") != "retention"
        or not re.fullmatch(r"[0-9a-f]{64}", str(parent_report.get("probe_sha256", "")))
        or parent_report.get("probe_sha256") != candidate_report.get("probe_sha256")
        or not isinstance(parent_items, list) or not isinstance(candidate_items, list)):
        raise ValueError("retention comparison requires complete parent and candidate reports")
    parent_by_id = {row.get("id"): row for row in parent_items}
    candidate_by_id = {row.get("id"): row for row in candidate_items}
    if (not parent_by_id or len(parent_by_id) != len(parent_items)
        or len(candidate_by_id) != len(candidate_items)
        or set(parent_by_id) != set(candidate_by_id)
        or any((parent_by_id[key].get("concept_id"), parent_by_id[key].get("category")) !=
               (candidate_by_id[key].get("concept_id"), candidate_by_id[key].get("category")) for key in parent_by_id)):
        raise ValueError("parent and candidate must be scored on the exact same unique retention probes")
    if any(
        not isinstance(row.get("full_response_exact"), bool)
        or not isinstance(row.get("category"), str)
        or not row["category"].strip()
        or not isinstance(row.get("concept_id"), str)
        or not row["concept_id"].strip()
        for row in parent_items + candidate_items
    ):
        raise ValueError("retention reports require category and boolean correctness for every probe")
    previously_mastered = [row for row in parent_items if row["full_response_exact"]]
    if not previously_mastered:
        return {
            "probe_type": "retention",
            "status": "not_previously_mastered",
            "baseline_mastered_items": 0,
            "retained_items": 0,
            "regressed_ids": [],
            "passed": None,
            "scope": "no prior capability demonstrated; cannot claim forgetting or retention",
        }
    retained_ids = {
        row["id"] for row in previously_mastered
        if candidate_by_id[row["id"]]["full_response_exact"]
    }
    regressed_ids = sorted(row["id"] for row in previously_mastered if row["id"] not in retained_ids)
    by_category = {}
    for row in previously_mastered:
        key = f'{row["concept_id"]}:{row["category"]}'
        metric = by_category.setdefault(key, {"concept_id": row["concept_id"], "category": row["category"], "retained": 0, "baseline_mastered": 0})
        metric["baseline_mastered"] += 1
        metric["retained"] += int(row["id"] in retained_ids)
    for category, metric in by_category.items():
        metric["retention_accuracy"] = metric["retained"] / metric["baseline_mastered"]
        metric["meets_minimum_items"] = metric["baseline_mastered"] >= minimum_items_per_category
        metric["meets_accuracy"] = metric["retention_accuracy"] >= minimum_accuracy
        metric["passed"] = metric["meets_minimum_items"] and metric["meets_accuracy"]
    return {
        "probe_type": "retention",
        "status": "measured",
        "baseline_mastered_items": len(previously_mastered),
        "retained_items": len(retained_ids),
        "regressed_ids": regressed_ids,
        "categories": by_category,
        "passed": all(row["passed"] for row in by_category.values()),
        "scope": "only parent-passed items count; unlearned parent items are not called forgotten",
    }
