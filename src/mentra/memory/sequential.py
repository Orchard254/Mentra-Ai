"""Sequential S1->S2->S3 learned-composition experiment harness (research-only, UNEXECUTED).

Deterministic; nothing is trained or written here. Sequential acquisition with
acquisition + retention measured at every stage; answer-masked whole-row
training via ``answer_windows`` + ``sample_rows``; strict MODEL-GENERATED
response evaluation (``parse_response``); paired statistics via
``paired_primary_family`` + ``paired_guardrail_family`` + ``classify_result``.
``compose_relation`` produces reference labels only; it never supplies model
predictions or intermediate answers. No sealed exam, no accepted-artifact change.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from statistics import fmean

import torch

from ..data.documents import Windows, answer_windows
from ..modeling.language import LanguageModel
from ..tokenization.bpe import ByteBPE
from .compositional import (
    CONDITIONS,
    EXPLORATORY,
    MIN_MEANINGFUL_EFFECT,
    N_SEEDS,
    PRIMARY_FAMILY_SIZE,
    PRIMARY_LEFT,
    PRIMARY_RIGHT,
    PRIMARY_ENDPOINTS,
    REPLAY_CONDITION,
    REPLAY_FRACTION,
    UNFAMILIAR,
    ABSTAIN,
    assert_replay_integrity,
    classify_result,
    is_known_answer,
    paired_primary_family,
    parse_response,
)
from .sampling import _replay_accounting
from .shortcuts import relation_balance, shortcut_baselines
from .continual import (
    AdaptiveMemoryModel,
    SharedSmallModel,
    evaluate_windows,
    train_condition_accounted,
)
from .guardrails import NON_INFERIORITY_MARGIN, macro_averaged_retention, paired_guardrail_family
from .synthetic import SyntheticExample, SyntheticDataset, attribute, transform

SEQUENTIAL_STAGES = ("S1", "S2", "S3")
SEEDS = (11, 23, 37, 41, 59)  # fixed five paired seeds; identical across conditions + endpoints
ANSWER_PREFIX = "Student: "
_SHARED_SMALL_TRAINABLE = 8192
_ADAPTIVE_BOTTLENECK = 16

def stage_windows(examples: list[SyntheticExample], tokenizer: ByteBPE, length: int, *, split: str) -> Windows:
    """Answer-masked whole-row windows for synthetic examples."""
    records = [e.as_record(split) for e in examples]
    return answer_windows(records, tokenizer, length, split=split, answer_prefix=ANSWER_PREFIX)

def _context_size(model: torch.nn.Module) -> int:
    cfg = getattr(model, "cfg", None) or getattr(model, "base", None).cfg
    return int(cfg.context_size)

def _loss(model: torch.nn.Module, data: Windows) -> float:
    if not data.inputs.shape[0]:
        raise ValueError("no retention/acquisition windows")
    return float(evaluate_windows(model, data)["loss"])

@torch.no_grad()
def model_generated_response(model: torch.nn.Module, tokenizer: ByteBPE, prompt: str, *,
                             max_new_tokens: int = 96, seed: int = 0) -> str:
    """Raw model-generated continuation. No teacher, no hardcoded answer, no symbolic solver."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    full = prompt
    if not full.endswith(ANSWER_PREFIX):
        full = full.rstrip() + ANSWER_PREFIX
    ids = [1, *tokenizer.encode(full)]
    ctx = _context_size(model)
    generated: list[int] = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            tokens = torch.tensor([ids[-ctx:]], dtype=torch.long)
            logits = model(tokens)[0][0, -1].clone()
            logits[[0, 1, 3]] = -torch.inf  # PAD,BOS,DOCSEP not emittable
            logits[tokenizer.vocab_size:] = -torch.inf
            next_id = int(logits.argmax())  # greedy, model-only
            generated.append(next_id)
            ids.append(next_id)
            if next_id == 2:  # EOS
                break
    finally:
        model.train(was_training)
    return tokenizer.decode(generated, errors="replace")

@dataclass(frozen=True)
class StrictEval:
    raw_response: str
    malformed: bool
    abstained: bool
    recognition: str | None
    answer: str | None
    knownness_confidence: float | None
    answer_confidence: float | None
    correct: bool
    target: str | None
    identity_known: bool

def evaluate_strict(model: torch.nn.Module, tokenizer: ByteBPE, example: SyntheticExample, *,
                    max_new_tokens: int = 96, seed: int = 0) -> StrictEval:
    """Strict model-generated response evaluation; malformed + abstention explicit."""
    raw = model_generated_response(model, tokenizer, example.prompt, max_new_tokens=max_new_tokens, seed=seed)
    try:
        response = parse_response(raw)
    except ValueError:
        return StrictEval(raw, True, False, None, None, None, None, False, example.answer, example.known)
    abstained = not is_known_answer(response)
    correct = bool(is_known_answer(response) and example.answer is not None and response.answer == example.answer)
    return StrictEval(raw, False, abstained, response.recognition, response.answer,
                      response.knownness_confidence, response.answer_confidence, correct, example.answer, example.known)

def score_split(model: torch.nn.Module, tokenizer: ByteBPE, examples: list[SyntheticExample], *,
                seed: int = 0) -> list[StrictEval]:
    return [evaluate_strict(model, tokenizer, e, seed=seed) for e in examples]

def accuracy(results: list[StrictEval]) -> float:
    """Fraction correct among ALL examples; malformed + abstentions count as not-correct (no silent drop)."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results)

@dataclass(frozen=True)
class RetentionMeasurement:
    stage: str
    retention_before: float
    retention_after: float
    retention_loss_change: float  # after - before on retention-stage dev

@dataclass(frozen=True)
class StageRecord:
    stage: str
    acquisition_loss_before: float | None
    acquisition_loss_after: float | None
    acquisition_loss_change: float | None
    acquisition_accuracy: float
    acquisition_malformed_rate: float
    acquisition_abstention_rate: float
    acquisition_raw: list[StrictEval]
    retention: list[RetentionMeasurement]
    training_losses: list[float]
    replay_accounting: dict

@dataclass(frozen=True)
class ConditionSeedEvidence:
    condition: str
    seed: int
    stages: list[StageRecord]
    composition_accuracy: float
    composition_malformed_rate: float
    composition_abstention_rate: float
    composition_raw: list[StrictEval]
    unfamiliar_rejection_rate: float
    unfamiliar_raw: list[StrictEval]
    negative_control_accuracy: float
    retention_macro_by_stage: dict
    total_supervised_tokens: int
    trainable_parameters: int
    base_weights_sha256_before: str
    base_weights_sha256_after: str
    calibration: dict | None = None  # calibration metrics from ACTUAL model-generated outputs (disjoint split)
    composition_shortcut_baselines: dict | None = None  # task-matched feature-only baselines; not model predictions
    negative_control_raw: list[StrictEval] | None = None  # raw model-generated negative-control evaluations (added after to maintain field order)

    def as_dict(self) -> dict:
        return asdict(self)

def _build_model(condition: str, base: LanguageModel, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    bare = copy.deepcopy(base)
    if condition == "shared":
        return bare
    if condition == "shared-replay":
        return copy.deepcopy(base)
    if condition == PRIMARY_RIGHT:  # shared-small
        return SharedSmallModel(copy.deepcopy(base), trainable=_SHARED_SMALL_TRAINABLE)
    if condition == PRIMARY_LEFT:  # stable-adaptive
        return AdaptiveMemoryModel(copy.deepcopy(base), bottleneck=_ADAPTIVE_BOTTLENECK)
    raise ValueError(f"unknown condition {condition!r}")

def run_condition_seed(*, base: LanguageModel, base_weights_sha256: str, tokenizer: ByteBPE, dataset: SyntheticDataset,
                       condition: str, seed: int, steps: int, token_budget: int, length: int,
                       learning_rate: float = 2e-4, max_new_tokens: int = 96) -> ConditionSeedEvidence:
    """Sequential acquisition S1->S2->S3 for one condition + one seed. No training executed by callers here."""
    from ..artifacts.language import weights_digest
    from .calibration import model_calibration_report
    if condition not in CONDITIONS:
        raise ValueError(f"conditions must be exactly {CONDITIONS!r}")
    model = _build_model(condition, base, seed)
    before = weights_digest(model.base if hasattr(model, "base") else model)
    stages: list[StageRecord] = []
    replay_pool: list[SyntheticExample] = []   # previously acquired TRAINING data only
    retention_dev: dict[str, Windows] = {}     # previously acquired retention-stage dev windows
    total_supervised = 0

    for stage in SEQUENTIAL_STAGES:
        train_examples = dataset.stage_training(stage)
        eval_examples = dataset.stage_eval(stage)
        train_win = stage_windows(train_examples, tokenizer, length, split="train")
        eval_win = stage_windows([e for e in eval_examples if e.known], tokenizer, length, split="development")
        # acquisition baseline: accepted-base/current model on NEW-stage dev BEFORE this stage's training
        acq_before = _loss(model, eval_win)
        # retention baseline snapshot for previously acquired stages BEFORE this stage's training
        pre_retention = {k: _loss(model, w) for k, w in retention_dev.items()}

        replay_win = None
        replay_examples: list[str] = []
        if condition == REPLAY_CONDITION and replay_pool:
            replay_win = stage_windows(replay_pool, tokenizer, length, split="train")
            replay_examples = [e.example_id for e in replay_pool]
        if condition == REPLAY_CONDITION and replay_win is not None:
            train_ids = [e.example_id for e in train_examples] + replay_examples
            assert_replay_integrity(replay_examples, train_ids, [e.example_id for e in eval_examples])
            replay_training_ids = [e.example_id for e in train_examples + replay_pool]
            assert_replay_integrity(replay_examples, replay_training_ids, [e.example_id for e in eval_examples])

        losses, train_accounting = train_condition_accounted(
            model, train_win, steps=steps, token_budget=token_budget, learning_rate=learning_rate,
            replay=replay_win, replay_fraction=REPLAY_FRACTION if replay_win is not None else 0.0,
            seed=seed, sampling="rows")
        total_supervised += train_accounting.total_supervised  # MEASURED actual sampled answer + EOS tokens
        acq_after = _loss(model, eval_win)
        strict = score_split(model, tokenizer, [e for e in eval_examples if e.known], seed=seed)
        acc = accuracy(strict)

        # retention on previously acquired stages AFTER this stage's training
        retention: list[RetentionMeasurement] = []
        for k, w in retention_dev.items():
            after = _loss(model, w)
            retention.append(RetentionMeasurement(k, pre_retention[k], after, after - pre_retention[k]))
        retention_sorted = sorted(retention, key=lambda r: r.stage)

        account = _replay_accounting(condition, train_accounting, train_examples=train_examples,
                                     replay_examples=replay_examples, eval_ids=[e.example_id for e in eval_examples])
        stages.append(StageRecord(stage, acq_before, acq_after, acq_after - acq_before, acc,
                                  _rate(strict, "malformed"), _rate(strict, "abstained"), strict,
                                  retention_sorted, list(losses), account))
        # advance: this stage's training becomes replay source; its dev becomes retention stage
        replay_pool.extend(train_examples)
        retention_dev[stage] = eval_win

    composition = score_split(model, tokenizer, dataset.composition, seed=seed)
    unfamiliar = score_split(model, tokenizer, [e for e in dataset.eval if not e.known], seed=seed)
    neg = score_split(model, tokenizer, dataset.negative_controls, seed=seed)
    # calibration from ACTUAL model-generated predictions on the disjoint calibration split
    cal_results = score_split(model, tokenizer, dataset.calibration, seed=seed)
    cal_identities = [e.identity for e in dataset.calibration]
    train_identities = [e.identity for e in dataset.training]
    eval_identities = [e.identity for e in dataset.eval + dataset.composition]
    calibration = model_calibration_report(
        cal_results, calibration_identities=cal_identities, training_identities=train_identities,
        eval_identities=eval_identities)
    after = weights_digest(model.base if hasattr(model, "base") else model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    retention_macro: dict = {}
    for st in stages:
        for r in st.retention:
            retention_macro.setdefault(r.stage, []).append(r.retention_loss_change)
    retention_macro = {k: fmean(v) for k, v in retention_macro.items()}
    return ConditionSeedEvidence(
        condition, seed, stages, accuracy(composition), _rate(composition, "malformed"), _rate(composition, "abstained"),
        composition, _unfamiliar_rejection(unfamiliar), unfamiliar, accuracy(neg), retention_macro,
        total_supervised, trainable, base_weights_sha256 or before, after, calibration,
        shortcut_baselines(dataset.composition, attribute_of=attribute, transform_of=transform),
        negative_control_raw=neg)

def _rate(results: list[StrictEval], attr: str) -> float:
    return sum(1 for r in results if getattr(r, attr)) / len(results) if results else 0.0

def _unfamiliar_rejection(results: list[StrictEval]) -> float:
    ok = sum(1 for r in results if not r.malformed and r.recognition == UNFAMILIAR and (r.answer == ABSTAIN or r.abstained))
    return ok / len(results) if results else 0.0

def retention_per_seed(candidate: ConditionSeedEvidence, reference: ConditionSeedEvidence) -> list[float]:
    """Per-stage retention diffs (candidate-minus-reference loss change on retention-stage dev)."""
    out = []
    for cand_stage in candidate.stages:
        for r in cand_stage.retention:
            ref = _find_retention(reference, cand_stage.stage, r.stage)
            if ref is not None:
                out.append((r.retention_after - r.retention_before) - (ref.retention_after - ref.retention_before))
    return out

def _find_retention(evidence: ConditionSeedEvidence, stage: str, retention_stage: str) -> RetentionMeasurement | None:
    for s in evidence.stages:
        if s.stage == stage:
            for r in s.retention:
                if r.stage == retention_stage:
                    return r
    return None

def _acquisition(evidence: ConditionSeedEvidence) -> list[float]:
    return [s.acquisition_loss_change for s in evidence.stages if s.acquisition_loss_change is not None]
def sequential_paired_report(*, evidences: list[ConditionSeedEvidence], base_checkpoint_sha256: str,
                             tokenizer_sha256: str, token_budget: int, steps: int, length: int,
                             leakage_clear: bool, negative_controls_flat: bool, not_compute_only: bool) -> dict:
    """Assemble per-seed per-stage raw evidence + paired stats + guardrails + classification."""
    by_condition_seed = {(e.condition, e.seed): e for e in evidences}
    seeds = sorted({e.seed for e in evidences})
    if len(seeds) != N_SEEDS:
        raise ValueError(f"exactly {N_SEEDS} paired seeds required")
    for condition in CONDITIONS:
        if any((condition, s) not in by_condition_seed for s in seeds):
            raise ValueError(f"missing condition {condition} for paired seeds")
    # enforce comparable total budgets across conditions (measured actuals, not nominal)
    per_pair_totals = [by_condition_seed[(c, s)].total_supervised_tokens for c in CONDITIONS for s in seeds]
    if any(t != per_pair_totals[0] for t in per_pair_totals):
        raise ValueError(f"comparable total budgets across conditions required; got {per_pair_totals}")
    cand, ref = PRIMARY_LEFT, PRIMARY_RIGHT
    composition_controls = [e.composition_shortcut_baselines for e in evidences]
    if any(value != composition_controls[0] for value in composition_controls[1:]):
        raise ValueError("composition shortcut baselines must be identical across paired conditions/seeds")

    # co-primary endpoints: transfer + composition, stable-adaptive minus shared-small, per seed
    # transfer = mean held-out acquisition accuracy across S1->S2->S3; composition = unseen-combination accuracy
    transfer = {s: fmean([st.acquisition_accuracy for st in by_condition_seed[(cand, s)].stages]) - fmean([st.acquisition_accuracy for st in by_condition_seed[(ref, s)].stages]) for s in seeds}
    composition = {s: by_condition_seed[(cand, s)].composition_accuracy - by_condition_seed[(ref, s)].composition_accuracy for s in seeds}
    primary = paired_primary_family({"transfer": transfer, "composition": composition})

    # guardrails: candidate stable-adaptive vs reference shared-small
    acquisition, retention_per_stage_raw, retention_stage_map = {}, {}, {}
    for s in seeds:
        c, r = by_condition_seed[(cand, s)], by_condition_seed[(ref, s)]
        stage_diffs = retention_per_seed(c, r)
        retention_stage_map[s], retention_per_stage_raw[str(s)] = stage_diffs, stage_diffs
        # acquisition guardrail: new-stage dev loss change candidate-minus-reference (final stage)
        acquisition[s] = (_acquisition(c) or [0.0])[-1] - (_acquisition(r) or [0.0])[-1]
    retention = macro_averaged_retention(retention_stage_map)  # per-seed macro over retention stages
    guardrails = paired_guardrail_family({"retention": retention, "acquisition": acquisition})

    classification = classify_result(primary_family=primary, guardrail_family=guardrails, mme=MIN_MEANINGFUL_EFFECT,
                                     leakage_clear=leakage_clear, negative_controls_flat=negative_controls_flat,
                                     not_compute_only=not_compute_only)
    return {
        "schema": "mentra-sequential-composition-report-v1", "status": "research_only_not_accepted",
        "protocol": EXPLORATORY, "learned_composition": "UNVERIFIED", "executed": False,
        "conditions": list(CONDITIONS), "sequential_stages": list(SEQUENTIAL_STAGES), "seed_ids": seeds,
        "n_seeds": N_SEEDS, "primary_left": cand, "primary_right": ref, "primary_endpoints": list(PRIMARY_ENDPOINTS),
        "primary_family_size": PRIMARY_FAMILY_SIZE, "mme": MIN_MEANINGFUL_EFFECT, "margin": NON_INFERIORITY_MARGIN,
        "replay_condition": REPLAY_CONDITION, "replay_fraction": REPLAY_FRACTION,
        "base_checkpoint_sha256": base_checkpoint_sha256, "tokenizer_sha256": tokenizer_sha256,
        "token_budget": token_budget, "steps": steps, "length": length,
        "per_seed_per_stage_raw": [e.as_dict() for e in evidences],
        "composition_shortcut_baselines": composition_controls[0],
        "paired": {"transfer": transfer, "composition": composition, "retention": retention, "acquisition": acquisition},
        "retention_per_stage_raw": retention_per_stage_raw, "retention_macro": "macro_averaged_multi_stage_retention",
        "budget_accounting": {"comparable_totals_across_conditions": True, "total_supervised_tokens_per_pair": per_pair_totals[0],
                              "measured_actuals": True, "replay_fraction": REPLAY_FRACTION, "replay_condition": REPLAY_CONDITION},
        "primary_family": _family_dict(primary), "guardrail_family": _family_dict(guardrails),
        "classification": classification, "leakage_clear": leakage_clear,
        "negative_controls_flat": negative_controls_flat, "not_compute_only": not_compute_only,
    }

def _family_dict(family) -> dict:
    return {"endpoint_names": list(family.endpoint_names), "alpha": family.alpha, "procedure": family.procedure,
            "endpoint_results": [(n, asdict(r)) for n, r in family.endpoint_results]}

def dry_run(*, base_checkpoint_sha256: str, tokenizer_sha256: str, tokenizer_vocab_size: int,
            dataset: SyntheticDataset, conditions=CONDITIONS, seeds=SEEDS, token_budget: int = 4096,
            steps: int = 4, length: int = 512, learning_rate: float = 2e-4, base_weights_sha256: str = "") -> dict:
    """No training, no side effects, no sealed access, no accepted-artifact write."""
    if len(seeds) != N_SEEDS:
        raise ValueError(f"exactly {N_SEEDS} paired seeds required")
    if tuple(conditions) != tuple(CONDITIONS):
        raise ValueError(f"conditions must be exactly {CONDITIONS!r}")
    if not (0 < length <= 512):
        raise ValueError("length must fit foundation context 512")
    if token_budget < 1 or steps < 1:
        raise ValueError("positive budget/steps required")
    return {
        "dry_run": True, "executed": False, "trains": False, "writes": False, "sealed_access": False,
        "accepted_artifacts_modified": False, "conditions": list(conditions), "seed_ids": list(seeds), "n_seeds": N_SEEDS,
        "sequential_stages": list(SEQUENTIAL_STAGES), "token_budget": token_budget, "steps": steps, "length": length,
        "learning_rate": learning_rate, "replay_condition": REPLAY_CONDITION, "replay_fraction": REPLAY_FRACTION,
        "replay_target_tokens": int(token_budget * REPLAY_FRACTION), "exact_fifteen_percent_guaranteed": False,
        "note": "replay + new share one total; nominal target vs MEASURED actual reported per stage; "
                "replay totals use per-step int(token_budget*0.15) (not guaranteed == int(total*0.15)); achieved fraction measured",
        "base_checkpoint_sha256": base_checkpoint_sha256, "base_weights_sha256": base_weights_sha256,
        "tokenizer_sha256": tokenizer_sha256, "tokenizer_vocab_size": tokenizer_vocab_size,
        "n_training": len(dataset.training), "n_eval": len(dataset.eval), "n_composition": len(dataset.composition),
        "n_calibration": len(dataset.calibration), "n_negative_controls": len(dataset.negative_controls),
        "combination_train": list(dataset.combination_train), "combination_eval": list(dataset.combination_eval),
        "nominal_total_tokens_per_condition": token_budget * steps * len(SEQUENTIAL_STAGES),
        "nominal_replay_tokens_per_condition": int(token_budget * REPLAY_FRACTION) * steps * (len(SEQUENTIAL_STAGES) - 1),
        "measured_actuals_reported_per_stage": True,
        "shortcut_baselines": shortcut_baselines(dataset.composition, attribute_of=attribute, transform_of=transform),
        "relation_balance_composition": relation_balance([e.answer for e in dataset.composition if e.answer]),
    }
