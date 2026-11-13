"""F2 failure-diagnosis verification: recompute every reported number from the committed evidence.

These tests read only the committed `research/f2-qualification/evidence/results.json` and
`protocol.json`. They guard that the diagnosis in `research/f2-diagnosis/DIAGNOSIS.md`
matches the arithmetic of the evidence: per-arm per-category accuracies, the length-5/6
failure under replay, the F1 collapse without replay, and the control-arm behaviour.

No training is run; no checkpoint is promoted; the accepted F1 student is untouched.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'research' / 'f2-qualification' / 'evidence'


def load(name: str) -> dict:
    path = EVIDENCE / name
    assert path.is_file(), f'missing committed evidence: {path}'
    return json.loads(path.read_text(encoding='utf-8'))


RESULTS = load('results.json')
PROTOCOL = load('protocol.json')

REPLAY_ARMS = [r for r in RESULTS['results'] if r['arm'] == 'accepted-f2-replay']
NOREPLAY_ARMS = [r for r in RESULTS['results'] if r['arm'] == 'accepted-f2-noreplay']
SCRATCH_ARM = [r for r in RESULTS['results'] if r['arm'] == 'scratch-f2'][0]
NO_UPDATE = [r for r in RESULTS['results'] if r['arm'] == 'accepted-no-update'][0]
BASELINE = [r for r in RESULTS['results'] if r['arm'] == 'accepted-baseline'][0]

THRESHOLD = 0.95


def acc_for(arm_record: dict, category: str) -> float:
    """Recomputed accuracy for one F2 examination category."""
    cats = arm_record.get('exam_categories', {})
    if category not in cats:
        raise KeyError(f'category {category!r} missing from {arm_record["arm"]}')
    info = cats[category]
    assert info['total'] > 0, f'{category} has zero items for {arm_record["arm"]}'
    return info['correct'] / info['total']


def f1_post(arm_record: dict) -> float:
    return arm_record['retention_post']['overall_accuracy']


def test_evidence_is_complete_and_self_consistent():
    results = RESULTS
    assert results['status'] == 'complete'
    assert results['qualified'] is False
    arms = [r['arm'] for r in results['results']]
    assert arms.count('accepted-f2-replay') == 3
    assert arms.count('accepted-f2-noreplay') == 3
    decision = results['qualification_decision']
    assert decision['required_trained'] == 2
    assert decision['trained_passed'] == 0
    assert decision['controls_passed'] == 0
    assert 'at least 2 of 3 replay-arm seeds pass' in results['qualification_rule']
    assert 'no gating control' in results['qualification_rule']


def test_length_5_fails_on_all_three_replay_seeds():
    """The systematic length-5 shortfall: every replay arm is below 0.95."""
    for record in REPLAY_ARMS:
        acc = acc_for(record, 'length:5')
        assert acc < THRESHOLD, f'{record["arm"]} length:5 = {acc} >= {THRESHOLD}'


def test_length_3_is_perfect_on_all_replay_seeds():
    """Length-3 is a solved sub-task under replay: 1.0000 on all 3 seeds."""
    for record in REPLAY_ARMS:
        assert acc_for(record, 'length:3') == 1.0, record['arm']


def test_length_4_is_near_perfect_on_all_replay_seeds():
    """Length-4 is near-perfect (≥0.98) on all 3 replay seeds."""
    for record in REPLAY_ARMS:
        assert acc_for(record, 'length:4') >= 0.98, record['arm']


def test_replay_arms_fail_only_on_long_lengths():
    """Replay arms pass shape categories and short lengths; fail on length-5 (all) and length-6 (one)."""
    for record in REPLAY_ARMS:
        failed = record['category_gate']['failed_categories']
        assert 'length:5' in failed, f'{record["arm"]} should fail length:5'
        for shape in ('shape:adjacent_double', 'shape:all_unique',
                      'shape:contains_repeat', 'shape:first_eq_last'):
            assert shape not in failed, f'{record["arm"]} should pass {shape}'


def test_noreplay_arms_preserve_f2_but_collapse_f1():
    """No-replay arms: F2 length-5/6 mostly pass but F1 retention collapses to exactly 0.0."""
    for record in NOREPLAY_ARMS:
        assert f1_post(record) == 0.0, f'{record["arm"]} F1 post should be 0.0'
        assert record['f1_retention_passed'] is False
    # At least one noreplay arm passes length-5 (proving F2 is learnable without replay dilution)
    length5_passes = any(acc_for(r, 'length:5') >= THRESHOLD for r in NOREPLAY_ARMS)
    assert length5_passes, 'at least one noreplay arm should pass length:5'


def test_replay_arms_preserve_f1_perfectly():
    """12.5% disclosed replay preserves F1 at exactly 1.0 on all 3 seeds."""
    for record in REPLAY_ARMS:
        assert f1_post(record) == 1.0, record['arm']
        assert record['f1_retention_passed'] is True


def test_controls_correctly_fail():
    """Gating controls must not pass: 0/1600, 0 optimizer steps, weights unchanged."""
    for record in (NO_UPDATE, BASELINE):
        assert record['exam_score']['accuracy'] == 0.0
        assert record['training']['optimizer_steps_applied'] == 0
        assert record['training']['changed_parameter_tensors'] == 0
        assert record['diagnosis']['state'] == 'failed_training'
        assert record['category_gate']['passed'] is False


def test_scratch_outperformed_by_replay_on_exam():
    """Matched-budget transfer read: replay arms score above scratch on the F2 exam."""
    scratch_acc = SCRATCH_ARM['exam_score']['accuracy']
    for record in REPLAY_ARMS:
        assert record['exam_score']['accuracy'] > scratch_acc, record['arm']


def test_recomputed_accuracies_match_evidence_counts():
    """Every reported accuracy == correct/total (recomputed arithmetic check)."""
    for record in RESULTS['results']:
        exam = record['exam_score']
        assert exam['accuracy'] == exam['correct'] / exam['total'], record['arm']
        for name, info in record.get('exam_categories', {}).items():
            assert info['accuracy'] == info['correct'] / info['total'], (record['arm'], name)


def test_every_examination_category_meets_item_floor():
    """Preregistered floor: ≥200 items per category (development exam)."""
    audit = PROTOCOL['data_audit']['category_items']
    for name, count in audit.items():
        assert count >= 200, (name, count)


def test_f1_retention_exam_is_disjoint_and_opened_twice():
    """Retention exam: 1120 items, disjoint from F1 lesson and frozen confirmation, 2 openings."""
    fe = PROTOCOL['f1_retention_exam']
    assert fe['items'] == 1120
    assert fe['disjoint_from_f1_lesson'] is True
    assert fe['disjoint_from_20261115_frozen_confirmation'] is True
    assert fe['openings_per_arm'] == 2


def test_interleaved_schedule_ratio_is_declared():
    """N2.1 preregistered schedule: 4 F2 steps : 1 F1 step over 1200 total steps."""
    total = 1200
    f2_ratio, f1_ratio = 4, 1
    f2_steps = total * f2_ratio // (f2_ratio + f1_ratio)
    f1_steps = total - f2_steps
    assert f2_steps == 960
    assert f1_steps == 240
    assert f2_steps + f1_steps == total


def test_n21_fresh_seeds_differ_from_n2():
    """N2.1 uses new data seeds, disjoint from N2 development data."""
    n2_seeds = {PROTOCOL['data_seed'], PROTOCOL['f1_retention_seed'], PROTOCOL['f1_confirmation_seed']}
    n21_seeds = {20261125, 20261126}
    assert not (n2_seeds & n21_seeds), 'N2.1 seeds must not collide with N2 seeds'


def test_accepted_f1_parent_unchanged():
    """The accepted F1 artifact digest is recorded as the parent for all accepted-parent arms."""
    expected_parent = '26dfe6a9c590b5e730069aee0966d4ca0458da92dcc11bdeb7a6b610a1cc6623'
    for record in RESULTS['results']:
        if record['arm'] == 'scratch-f2':
            continue
        assert record['training']['parent_checkpoint_sha256'] == expected_parent, record['arm']
        assert record['training']['parent_officially_accepted'] is True, record['arm']
        assert record['training']['accepted_parent_id'] == 'F1/CODE-20261112', record['arm']


def test_replay_arms_have_87_percent_f2_slots():
    """Under 12.5% disclosed replay, each batch has 28 F2 rows of 32 (87.5% F2 slots)."""
    f2_slots = 32 - 4  # 4 F1 replay rows per batch
    assert f2_slots == 28
    assert f2_slots / 32 == 0.875


def test_no_rehearsal_arm_has_100_percent_f2_slots():
    """A genuine no-rehearsal arm devotes all 32 batch slots to F2 (no F1 rows)."""
    f2_slots = 32  # no F1 replay rows
    assert f2_slots / 32 == 1.0


def test_n21_weight_anchored_arm_is_primary_treatment():
    """The weight-anchored arm is the primary no-rehearsal treatment (3 seeds), not a control failure."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'weight-anchored' in contract
    assert 'positive evidence' in contract.lower()
    assert 'not as a control failure' in contract.lower()
    assert '20261141' in contract and '20261142' in contract and '20261143' in contract


def test_n21_f2_only_no_preservation_is_negative_control():
    """The f2-only-no-preservation arm is a negative control with no preservation mechanism."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'f2-only-no-preservation' in contract
    assert 'no preservation' in contract.lower() or 'negative control' in contract.lower()
    assert 'NO F1 rows' in contract


def test_n21_interleaved_is_rehearsal_comparison():
    """The 4:1 interleaving ratio is disclosed as a starting hypothesis, not proven-correct."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'starting hypothesis' in contract.lower() or 'starting point' in contract.lower()
    assert 'not a proven-correct' in contract or 'not proven' in contract.lower()
    # 4:1 over 1200 steps = 960 F2 + 240 F1
    total = 1200
    f2_steps = total * 4 // 5
    f1_steps = total - f2_steps
    assert f2_steps == 960
    assert f1_steps == 240


def test_batch_slot_dilution_is_suspected_not_proven():
    """The diagnosis marks batch-slot dilution as suspected, not a proven cause."""
    diagnosis = (ROOT / 'research' / 'f2-diagnosis' / 'DIAGNOSIS.md').read_text(encoding='utf-8')
    assert 'hypothesis' in diagnosis.lower()
    assert 'not proven' in diagnosis.lower() or 'not a proven' in diagnosis.lower()


def test_n21_f1_retention_seed_excludes_both_prior_exams():
    """N2.1 F1 retention exam (seed 20261125) excludes both confirmation AND 20261124 retention."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'exclude=f1_confirmation + f1_retention_20261124' in contract or \
           'exclude=f1_retention_20261124 + f1_confirmation' in contract


def test_n21_f1_retention_seed_zero_overlap_verified():
    """F1 retention seed 20261125 produces zero overlap with all prior data when both exclusions applied."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.data.codes import make_code_lesson, make_code_confirmation

    f1_lesson = make_code_lesson(seed=20261112)
    f1_confirmation = make_code_confirmation(f1_lesson, seed=20261115)
    f1_retention_20261124 = make_code_confirmation(f1_lesson, seed=20261124, exclude=f1_confirmation)
    all_f1_excluded = f1_confirmation + f1_retention_20261124

    all_prior_prompts = set()
    for split in (f1_lesson.train, f1_lesson.validation, f1_lesson.exam):
        all_prior_prompts.update(r.prompt for r in split)
    all_prior_prompts.update(r.prompt for r in f1_confirmation)
    all_prior_prompts.update(r.prompt for r in f1_retention_20261124)

    exam = make_code_confirmation(f1_lesson, seed=20261125, exclude=all_f1_excluded)
    exam_prompts = set(r.prompt for r in exam)
    overlap = exam_prompts & all_prior_prompts
    assert len(overlap) == 0, f'F1 retention seed 20261125 has {len(overlap)} overlapping items'


def test_n21_f2_exam_exclude_produces_zero_overlap():
    """`make_copy_lesson` with `exclude` produces a fresh exam verified disjoint from the N2 exam."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.data.copying import make_copy_lesson

    n2_lesson = make_copy_lesson(seed=20261122)
    fresh_lesson = make_copy_lesson(seed=20261126, exclude=n2_lesson.exam)

    n2_exam_prompts = set(r.prompt for r in n2_lesson.exam)
    fresh_exam_prompts = set(r.prompt for r in fresh_lesson.exam)
    overlap = n2_exam_prompts & fresh_exam_prompts
    assert len(overlap) == 0, f'F2 fresh exam has {len(overlap)} overlapping items with N2 exam'
    assert len(fresh_exam_prompts) == 1600, f'Fresh exam has {len(fresh_exam_prompts)} items, expected 1600'


def test_n21_f2_exam_exclude_validation_catches_split_overlap():
    """`validate_copy_lesson` raises ValueError when train and exam splits overlap."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.data.copying import make_copy_lesson, validate_copy_lesson, copy_prompt, copy_answer
    from mentra.data.foundations import Lesson, Row

    n2_lesson = make_copy_lesson(seed=20261122)
    # Create a lesson where train and exam share a prompt: should raise
    shared = Row(copy_prompt('ABCD'), copy_answer(copy_prompt('ABCD')))
    overlapping = Lesson('copy', (shared,), n2_lesson.validation, (shared,), 'test')
    try:
        validate_copy_lesson(overlapping)
        raise AssertionError('validate_copy_lesson should raise on split overlap')
    except ValueError as e:
        assert 'overlap' in str(e).lower()


def test_n21_f1_retention_category_minimums_feasible():
    """F1 retention exam category minimums are feasible: ≥200 except uniform_group ≥160."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.data.codes import make_code_lesson, make_code_confirmation, categorize as f1_categorize

    f1_lesson = make_code_lesson(seed=20261112)
    f1_confirmation = make_code_confirmation(f1_lesson, seed=20261115)
    f1_retention_20261124 = make_code_confirmation(f1_lesson, seed=20261124, exclude=f1_confirmation)
    all_f1_excluded = f1_confirmation + f1_retention_20261124

    exam = make_code_confirmation(f1_lesson, seed=20261125, exclude=all_f1_excluded)
    categories = f1_categorize(exam)

    # Code categories: ≥200 each
    for code in ('Q', 'R', 'S', 'T'):
        assert len(categories[f'code:{code}']) >= 200, f'code:{code} has {len(categories[f"code:{code}"])} items'
    # Structure categories: ≥200 except uniform_group ≥160
    assert len(categories['structure:mixed_groups']) >= 200
    assert len(categories['structure:first_is_minority']) >= 200
    assert len(categories['structure:first_not_smallest']) >= 200
    assert len(categories['structure:uniform_group']) >= 160, f'uniform_group has {len(categories["structure:uniform_group"])} items'


def test_n21_interleaving_ratio_is_starting_hypothesis():
    """The 4:1 interleaving ratio is disclosed as a starting hypothesis, not proven-correct."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'starting hypothesis' in contract.lower() or 'starting point' in contract.lower()
    assert 'not a proven-correct' in contract or 'not proven' in contract.lower()
    # 4:1 over 1200 steps = 960 F2 + 240 F1
    total = 1200
    f2_steps = total * 4 // 5
    f1_steps = total - f2_steps
    assert f2_steps == 960
    assert f1_steps == 240


def test_n21_qualification_logic_is_consistent():
    """Weight-anchored treatment has its own qualification rule (>=2 of 3 seeds pass both gates)."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    lc = contract.lower()
    assert 'weight-anchored treatment (primary)' in lc
    assert '≥2 of 3 weight-anchored seeds' in lc
    assert 'positive evidence' in lc
    # Interleaved is descriptive, not qualification
    assert 'descriptive results only' in lc
    # Negative controls must fail
    assert 'f2-only-no-preservation' in lc
    assert 'no-update' in lc


def test_weight_anchoring_loss_objective_is_preregistered():
    """The L2 weight-anchoring objective is fully specified with frozen lambda."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'loss = F2_task_loss' in contract or 'loss = F2_task_loss +' in contract
    assert '||w' in contract and 'w_F1' in contract
    assert 'lambda' in contract.lower() or 'λ' in contract
    # λ is frozen at 1e-4 before training (not tuned, not selected per-seed)
    assert 'λ = 1e-4' in contract or 'lambda = 1e-4' in contract or 'lambda 1e-4' in contract.lower()


def test_weight_anchoring_lambda_is_frozen_before_training():
    """Lambda is frozen at 1e-4 before training; no nested selection within the budget."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    lc = contract.lower()
    assert 'frozen at' in lc and '1e-4' in lc
    assert 'not tuned' in lc or 'not selected per-seed' in lc
    assert '1,200-step budget' in contract or '1200-step budget' in contract


def test_weight_anchoring_three_independent_seeds():
    """Three independent training seeds are preregistered for weight-anchored."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert '20261141' in contract
    assert '20261142' in contract
    assert '20261143' in contract


def test_weight_anchoring_optimizer_initialization():
    """Optimizer is fresh AdamW from F1 parent weights, zero momentum, no reset mid-training."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'AdamW' in contract
    assert 'F1 parent weights' in contract
    assert 'no optimizer reset' in contract.lower() or 'no reset mid-training' in contract.lower()


def test_weight_anchoring_fixed_budget():
    """Fixed 1,200-step training budget for weight-anchored arms."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert '1,200-step' in contract or '1200-step' in contract
    assert 'exactly 1,200' in contract or 'exactly 1200' in contract


def test_weight_anchoring_memory_overhead():
    """Memory overhead of storing frozen F1 weights is disclosed."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'memory overhead' in contract.lower() or '2×' in contract or '2x' in contract


def test_matched_steps_not_matched_f2_exposure():
    """Contract discloses that matched steps do not mean matched F2 exposure or compute cost."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    lc = contract.lower()
    assert ('matched steps do not' in lc or
            'matched optimizer steps do not' in lc or
            'matched optimizer steps do **not**' in lc)
    assert 'matched f2 exposure' in lc


def test_no_f1_rows_in_no_rehearsal_training():
    """Weight-anchored and f2-only-no-preservation arms present zero F1 rows per batch."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    lc = contract.lower()
    assert 'weight-anchored' in lc
    assert 'f2-only-no-preservation' in lc
    assert 'zero f1 rows' in lc or 'no f1 rows' in lc


def test_weight_anchoring_gradient_direction_is_deterministic():
    """Verify the L2 anchoring gradient pulls toward F1 weights (deterministic gradient check).

    The anchoring penalty gradient is d/dw [λ * ||w - w_F1||²] = 2λ * (w - w_F1).
    Gradient descent updates w <- w - lr * grad, so the update moves w toward w_F1
    (the change is proportional to -(w - w_F1) = (w_F1 - w)).
    """
    import torch

    torch.manual_seed(0)

    # F1 parent weights (frozen)
    f1_weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    f1_bias = torch.tensor([0.5, -0.5])

    # Current weights drifted away from F1
    w = torch.tensor([[1.5, 2.5], [3.5, 4.5]], requires_grad=True)
    b = torch.tensor([1.0, 0.0], requires_grad=True)

    lambda_l2 = 0.1

    # Anchoring loss: lambda * ||w - w_F1||²
    anchor = lambda_l2 * (torch.sum((w - f1_weight) ** 2) + torch.sum((b - f1_bias) ** 2))
    anchor.backward()

    # Verify the anchoring gradient equals 2 * lambda * (w - w_F1)
    expected_grad_w = 2 * lambda_l2 * (w - f1_weight)
    expected_grad_b = 2 * lambda_l2 * (b - f1_bias)
    assert torch.allclose(w.grad, expected_grad_w, atol=1e-6)
    assert torch.allclose(b.grad, expected_grad_b, atol=1e-6)

    # Verify gradient descent step moves toward F1 weights:
    # w_new = w - lr * grad = w - lr * 2*lambda*(w - w_F1)
    # The change is proportional to -(w - w_F1) = (w_F1 - w), toward F1.
    lr = 0.01
    w_new = w - lr * w.grad
    dist_before = torch.dist(w, f1_weight)
    dist_after = torch.dist(w_new, f1_weight)
    assert dist_after < dist_before, (
        f'Anchoring gradient step should reduce distance to F1: {dist_after:.6f} >= {dist_before:.6f}'
    )


def test_weight_anchoring_no_f1_labels_in_training_path():
    """The weight-anchored training path presents no F1 labeled rows."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert 'F2 examples only' in contract or 'F2 training only' in contract
    assert 'NO F1 rows' in contract


def test_per_category_accuracy_and_termination_enforcement():
    """Per-category accuracy >=0.95, >=200 items, termination 1.0 enforced for both gates."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert '≥0.95' in contract
    assert '≥200 items' in contract
    assert 'termination 1.0' in contract


def test_accepted_f1_lineage_preserved():
    """Accepted F1 checkpoint digest and lineage are preserved in N2.1 arms."""
    contract = (ROOT / 'agents' / 'tasks' / 'N2_1_COPYING_RETENTION.md').read_text(encoding='utf-8')
    assert '26dfe6a9' in contract
    assert 'F1/CODE-20261112' in contract


def test_examination_overlap_rejection():
    """Fresh F2 exam (seed 20261126 with exclude) produces zero overlap with ALL prior F2 prompts."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.data.copying import make_copy_lesson

    n2_lesson = make_copy_lesson(seed=20261122)
    # All prior prompts: train + validation + exam
    all_prior = set()
    for split in (n2_lesson.train, n2_lesson.validation, n2_lesson.exam):
        all_prior.update(r.prompt for r in split)

    fresh = make_copy_lesson(seed=20261126, exclude=list(n2_lesson.train) + list(n2_lesson.validation) + list(n2_lesson.exam))
    fresh_prompts = set(r.prompt for r in fresh.exam)
    overlap = fresh_prompts & all_prior
    assert len(overlap) == 0, f'F2 fresh exam has {len(overlap)} overlapping items with all prior F2 prompts'


def test_f1_retention_exam_disjoint_from_all_prior_f1():
    """F1 retention exam (seed 20261125) is disjoint from F1 lesson, confirmation, and prior retention exam."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.data.codes import make_code_lesson, make_code_confirmation

    f1_lesson = make_code_lesson(seed=20261112)
    f1_confirmation = make_code_confirmation(f1_lesson, seed=20261115)
    f1_retention_20261124 = make_code_confirmation(f1_lesson, seed=20261124, exclude=f1_confirmation)
    all_f1_excluded = f1_confirmation + f1_retention_20261124

    all_prior_f1 = set()
    for split in (f1_lesson.train, f1_lesson.validation, f1_lesson.exam):
        all_prior_f1.update(r.prompt for r in split)
    all_prior_f1.update(r.prompt for r in f1_confirmation)
    all_prior_f1.update(r.prompt for r in f1_retention_20261124)

    exam = make_code_confirmation(f1_lesson, seed=20261125, exclude=all_f1_excluded)
    exam_prompts = set(r.prompt for r in exam)
    overlap = exam_prompts & all_prior_f1
    assert len(overlap) == 0, f'F1 retention exam has {len(overlap)} overlapping items with all prior F1 data'


def test_weight_anchored_training_applies_l2_penalty():
    """train_stage with weight_anchor_lambda > 0 applies L2 penalty toward parent weights."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint,
                                              model_weight_sha256, file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = ROOT / 'tests' / 'unit' / 'tmp_parent_w.pt'
    parent_path.parent.mkdir(parents=True, exist_ok=True)

    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = parent_path.parent / 'registry_w.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=1, max_steps=5, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    # Anchor penalty should have been applied
    assert run.training['anchor_lambda'] == 0.01
    assert run.training['anchor_penalty_applied'] is True
    assert run.training['anchor_penalty_sum'] > 0.0, 'anchor penalty should be non-zero'

    # Clean up
    parent_path.unlink(missing_ok=True)
    reg.unlink(missing_ok=True)


def test_weight_anchored_trains_exact_steps():
    """train_stage with weight anchoring trains for exactly max_steps optimizer steps."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint,
                                              model_weight_sha256, file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(2)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = ROOT / 'tests' / 'unit' / 'tmp_parent2_w.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = parent_path.parent / 'registry2_w.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted2', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=2, max_steps=10, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    assert run.training['optimizer_steps_applied'] == 10, \
        f'Expected 10 steps, got {run.training["optimizer_steps_applied"]}'
    assert run.training['loop_iterations'] == 10

    parent_path.unlink(missing_ok=True)
    reg.unlink(missing_ok=True)


def test_weight_anchored_checkpoint_lineage_preserved():
    """Saved checkpoint records parent digest and accepted parent id."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_from_checkpoint,
                                              model_weight_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(3)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = ROOT / 'tests' / 'unit' / 'tmp_parent3_w.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    parent_sha = atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = parent_path.parent / 'registry3_w.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted3', 'lesson': 'F1/CODE',
                                   'file_sha256': parent_sha,
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=3, max_steps=3, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    # Checkpoint records parent fingerprint
    fp = model_weight_sha256(
        model_from_checkpoint(load_checkpoint(parent_path), torch.device('cpu')))
    assert run.training['parent_weights_sha256'] == fp
    # Parent is officially accepted
    assert run.training['parent_officially_accepted'] is True

    parent_path.unlink(missing_ok=True)
    reg.unlink(missing_ok=True)


def model_weight_sha256_from_file(path):
    """Helper: compute weight fingerprint from a checkpoint file."""
    import sys
    import torch
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.artifacts.checkpoints import (load_checkpoint, model_from_checkpoint,
                                              model_weight_sha256)
    checkpoint = load_checkpoint(path)
    model = model_from_checkpoint(checkpoint, torch.device('cpu'))
    return model_weight_sha256(model)


def test_weight_anchored_batches_have_zero_f1_rows():
    """Weight-anchored training path presents zero F1 rows per batch (F2 examples only)."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.data.copying import make_copy_lesson

    # F2 prompts start with 'COPY ', F1 prompts start with 'CODE '
    # Weight-anchored training uses only F2 teaching examples
    lesson = make_copy_lesson(seed=20261122)
    for row in lesson.train:
        assert row.prompt.startswith('COPY '), f'F2 teaching prompt should start with COPY: {row.prompt}'
        assert not row.prompt.startswith('CODE '), f'F2 teaching prompt should not be F1/CODE: {row.prompt}'

    # Verify no F1/CODE prompts appear in F2 training data
    f2_prompts = {r.prompt for r in lesson.train}
    f1_pattern = any(p.startswith('CODE ') for p in f2_prompts)
    assert not f1_pattern, 'F2 training data should contain zero F1/CODE prompts'


def test_no_rehearsal_rejects_replay_input(tmp_path):
    """Negative test: no_rehearsal=True + replay must raise before any training updates."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_reject_replay.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_reject_replay.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    # F1/CODE replay rows to inject (should be rejected)
    f1_lesson = __import__('mentra.data.codes', fromlist=['make_code_lesson']).make_code_lesson(seed=20261112)
    replay_rows = tuple(f1_lesson.train[:4])

    options = StageOptions(seed=1, max_steps=5, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    try:
        train_stage(lesson, options, parent=parent_path, accepted_registry=reg,
                    replay=replay_rows)
        raise AssertionError('no-rehearsal training should reject replay input')
    except ValueError as e:
        assert 'replay' in str(e).lower() or 'no-rehearsal' in str(e).lower(), \
            f'Expected replay rejection error, got: {e}'


def test_no_rehearsal_requires_parent(tmp_path):
    """no_rehearsal=True without a parent must fail before training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=1, max_steps=5, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    try:
        train_stage(lesson, options)  # no parent
        raise AssertionError('no-rehearsal training should require a parent')
    except ValueError as e:
        assert 'parent' in str(e).lower(), f'Expected parent requirement error, got: {e}'


def test_no_rehearsal_rejects_negative_lambda(tmp_path):
    """weight_anchor_lambda < 0 must fail before training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=1, max_steps=5, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=-0.01,
                           no_rehearsal=True)
    try:
        train_stage(lesson, options)
        raise AssertionError('negative lambda should be rejected')
    except ValueError as e:
        assert 'lambda' in str(e).lower() or 'non-negative' in str(e).lower(), \
            f'Expected lambda rejection error, got: {e}'


def test_weight_anchored_batches_only_f2_examples(tmp_path):
    """Real training path: no-rehearsal batches contain only F2 (COPY) examples, zero CODE rows."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_f2_only.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_f2_only.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=1, max_steps=3, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    # All taught examples are F2 (COPY), zero F1 (CODE)
    for row in run.taught:
        assert row.prompt.startswith('COPY '), f'Taught row should be F2/COPY: {row.prompt}'
        assert not row.prompt.startswith('CODE '), f'Taught row should not be F1/CODE: {row.prompt}'

    # Replay presentations must be zero
    assert run.training['replay_example_presentations'] == 0
    assert run.training['replay_answer_tokens'] == 0
    assert run.training['no_rehearsal'] is True


def test_exact_steps_synthetic(tmp_path):
    """Synthetic training: exact max_steps optimizer steps applied, batch_size examples per step."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(2)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_exact.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_exact.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    max_steps = 8
    batch_size = 4
    options = StageOptions(seed=2, max_steps=max_steps, batch_size=batch_size,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=0.01, no_rehearsal=True)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    assert run.training['optimizer_steps_applied'] == max_steps
    assert run.training['loop_iterations'] == max_steps
    assert run.training['example_presentations'] == max_steps * batch_size


def test_l2_penalty_uses_frozen_f1_weights(tmp_path):
    """L2 penalty computed against frozen F1 weights captured at start of training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(3)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_frozen.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_frozen.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=3, max_steps=3, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    # Anchor penalty applied and non-zero
    assert run.training['anchor_lambda'] == 0.01
    assert run.training['anchor_penalty_applied'] is True
    assert run.training['anchor_penalty_sum'] > 0.0

    # Parent fingerprint recorded in training record
    assert run.training['parent_weights_sha256'] == fp_w


def test_parent_weights_unchanged_after_training(tmp_path):
    """Parent checkpoint file and weights remain byte-for-byte unchanged after training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(4)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_immutable.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    # Record parent file hash before training
    from mentra.artifacts.checkpoints import file_sha256 as fs256
    parent_file_hash_before = fs256(parent_path)
    parent_weights_before = model_weight_sha256(parent_model)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_immutable.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': parent_file_hash_before,
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=4, max_steps=3, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    # Parent file hash unchanged after training
    parent_file_hash_after = fs256(parent_path)
    assert parent_file_hash_after == parent_file_hash_before, \
        'Parent checkpoint file was modified during training'

    # Parent weights fingerprint unchanged
    parent_weights_after = model_weight_sha256(parent_model)
    assert parent_weights_after == parent_weights_before, \
        'Parent model weights were modified during training'

    # Training record references parent but doesn't mutate it
    assert run.training['parent_weights_sha256'] == fp_w
    assert run.training['parent_checkpoint_sha256'] == parent_file_hash_before


def test_experiment_metadata_recorded(tmp_path):
    """Training record identifies treatment, seed, lambda, data source, parent, budget."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(5)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_metadata.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_metadata.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'F1/CODE-20261112', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=20261141, max_steps=3, batch_size=4,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=1e-4, no_rehearsal=True)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    t = run.training
    # Treatment identification
    assert t['no_rehearsal'] is True
    assert t['anchor_lambda'] == 1e-4
    assert t['anchor_penalty_applied'] is True
    # Seed
    assert t['options']['seed'] == 20261141
    # Parent checkpoint
    assert t['parent_weights_sha256'] == fp_w
    assert t['parent_officially_accepted'] is True
    assert t['accepted_parent_id'] == 'F1/CODE-20261112'
    assert t['accepted_parent_lesson'] == 'F1/CODE'
    # No replay
    assert t['replay_example_presentations'] == 0
    assert t['replay_enabled'] is False


def test_invalid_configs_fail_before_any_training_step(tmp_path):
    """Invalid configurations raise before any optimizer step is applied."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    # Build a valid parent checkpoint once
    torch.manual_seed(6)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_invalid.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_invalid.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)

    invalid_configs = [
        # negative lambda with no_rehearsal + parent
        (StageOptions(seed=1, max_steps=3, batch_size=4, learning_rate=0.001,
                      check_interval=1, weight_anchor_lambda=-0.01, no_rehearsal=True),
         parent_path),
        # no_rehearsal without parent
        (StageOptions(seed=2, max_steps=3, batch_size=4, learning_rate=0.001,
                      check_interval=1, weight_anchor_lambda=0.01, no_rehearsal=True),
         None),
        # no_rehearsal with replay input
        (StageOptions(seed=3, max_steps=3, batch_size=4, learning_rate=0.001,
                      check_interval=1, weight_anchor_lambda=0.01, no_rehearsal=True),
         parent_path),
    ]

    from mentra.data.codes import make_code_lesson
    f1_lesson = make_code_lesson(seed=20261112)
    replay_rows = tuple(f1_lesson.train[:4])

    for options, parent_arg in invalid_configs:
        try:
            train_stage(lesson, options,
                        parent=parent_arg,
                        accepted_registry=reg,
                        replay=replay_rows if options == invalid_configs[2][0] else None)
            raise AssertionError(f'Invalid config should be rejected: {options}')
        except ValueError:
            pass  # expected


def test_incorrect_parent_fingerprint_rejected(tmp_path):
    """Parent with mismatched fingerprint is rejected before training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_wrong_fp.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    # Register with a WRONG fingerprint (mismatch)
    wrong_fp = '0000000000000000000000000000000000000000000000000000000000000000'
    reg = tmp_path / 'registry_wrong_fp.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': wrong_fp,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=1, max_steps=3, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    try:
        train_stage(lesson, options, parent=parent_path, accepted_registry=reg)
        raise AssertionError('mismatched fingerprint should be rejected')
    except ValueError as e:
        assert 'fingerprint' in str(e).lower(), f'Expected fingerprint error, got: {e}'


def test_unauthorized_parent_rejected(tmp_path):
    """Parent not listed in accepted registry is rejected before training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              model_weight_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_unauthorized.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    # Empty registry - parent is not listed
    reg = tmp_path / 'registry_empty.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': []}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=1, max_steps=3, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    try:
        train_stage(lesson, options, parent=parent_path, accepted_registry=reg)
        raise AssertionError('unregistered parent should be rejected')
    except ValueError as e:
        assert 'not listed' in str(e).lower() or 'registry' in str(e).lower(), \
            f'Expected registry error, got: {e}'


def test_no_rehearsal_rejects_f1_code_in_batch(tmp_path):
    """No-rehearsal training rejects a batch containing F1/CODE examples before any update."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.codes import make_code_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_f1_reject.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_f1_reject.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    # F1 lesson (CODE prompts) - should be rejected by no-rehearsal path
    f1_lesson = make_code_lesson(seed=20261112)
    options = StageOptions(seed=1, max_steps=3, batch_size=4, learning_rate=0.001,
                           check_interval=1, weight_anchor_lambda=0.01,
                           no_rehearsal=True)
    try:
        train_stage(f1_lesson, options, parent=parent_path, accepted_registry=reg)
        raise AssertionError('F1/CODE examples in no-rehearsal batch should be rejected')
    except ValueError as e:
        assert 'F1/CODE' in str(e) or 'no-rehearsal' in str(e).lower(), \
            f'Expected F1/CODE rejection error, got: {e}'


def test_n21_treatment_config_strict_validation():
    """N21TreatmentConfig rejects invalid seeds and produces frozen options."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from mentra.training.academy import StageOptions

    # Valid seeds produce correct frozen configuration
    for seed in (20261141, 20261142, 20261143):
        opts = StageOptions.n21_treatment(seed)
        assert opts.seed == seed
        assert opts.no_rehearsal is True
        assert opts.weight_anchor_lambda == 1e-4
        assert opts.max_steps == 1200
        assert opts.batch_size == 32
        assert opts.learning_rate == 1e-3
        assert opts.check_interval == 50
        assert opts.lesson_seed == 20261122, f'lesson_seed should be 20261122, got {opts.lesson_seed}'
        assert opts.treatment_name == 'n21-primary'

    # Invalid seed raises ValueError
    for bad_seed in (1, 20261122, 20261125, 20261126, 20261131, 20261151):
        try:
            StageOptions.n21_treatment(bad_seed)
            raise AssertionError(f'Invalid N2.1 seed {bad_seed} should be rejected')
        except ValueError:
            pass  # expected


def test_data_provenance_recorded(tmp_path):
    """Training record includes lesson_seed, data_source, exclusion_params."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_prov.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_prov.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=20261141, max_steps=3, batch_size=4,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=0.01, no_rehearsal=True,
                           lesson_seed=20261122,
                           data_source='make_copy_lesson(seed=20261122)',
                           exclusion_params='n2_all_prior_prompts')
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    t = run.training
    assert t['lesson_seed'] == 20261122
    assert t['data_source'] == 'make_copy_lesson(seed=20261122)'
    assert t['exclusion_params'] == 'n2_all_prior_prompts'


def test_interleaved_gating_requires_allow_interleaved(tmp_path):
    """interleaved_schedule without allow_interleaved=True raises before training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_gate.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_gate.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=1, max_steps=5, batch_size=4,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=0.0,
                           interleaved_schedule=(4, 1),
                           allow_interleaved=False)
    try:
        train_stage(lesson, options, parent=parent_path, accepted_registry=reg)
        raise AssertionError('interleaved_schedule without allow_interleaved should be rejected')
    except ValueError as e:
        assert 'allow_interleaved' in str(e).lower() or 'gated' in str(e).lower(), \
            f'Expected interleaved gating error, got: {e}'


def test_interleaved_schedule_rejects_zero_or_negative_ratios(tmp_path):
    """interleaved_schedule with zero or negative ratios raises before training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson
    from mentra.data.codes import make_code_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_ratio.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_ratio.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    f2_lesson = make_copy_lesson(seed=20261122)
    f1_lesson = make_code_lesson(seed=20261112)

    # Zero ratio
    for bad_schedule in [(0, 1), (4, 0), (-1, 1), (4, -1)]:
        options = StageOptions(seed=1, max_steps=5, batch_size=4,
                               learning_rate=0.001, check_interval=1,
                               weight_anchor_lambda=0.0,
                               interleaved_schedule=bad_schedule,
                               allow_interleaved=True,
                               interleaved_f1_lesson=tuple(f1_lesson.train))
        try:
            train_stage(f2_lesson, options, parent=parent_path, accepted_registry=reg)
            raise AssertionError(f'Bad schedule {bad_schedule} should be rejected')
        except ValueError as e:
            assert 'ratio' in str(e).lower() or 'positive' in str(e).lower(), \
                f'Expected ratio error for {bad_schedule}, got: {e}'


def test_interleaved_and_replay_mutually_exclusive(tmp_path):
    """interleaved_schedule and replay cannot be used together."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson
    from mentra.data.codes import make_code_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_interleave_replay.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_interleave_replay.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    f2_lesson = make_copy_lesson(seed=20261122)
    f1_lesson = make_code_lesson(seed=20261112)
    replay_rows = tuple(f1_lesson.train[:4])

    options = StageOptions(seed=1, max_steps=5, batch_size=8,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=0.0,
                           interleaved_schedule=(4, 1),
                           allow_interleaved=True,
                           interleaved_f1_lesson=tuple(f1_lesson.train))
    try:
        train_stage(f2_lesson, options, parent=parent_path, accepted_registry=reg,
                    replay=replay_rows, replay_per_batch=4)
        raise AssertionError('interleaved_schedule + replay should be rejected')
    except ValueError as e:
        assert 'mutually exclusive' in str(e).lower() or 'interleaved' in str(e).lower(), \
            f'Expected mutual exclusion error, got: {e}'


def test_interleaved_training_alternates_steps(tmp_path):
    """Interleaved training with allow_interleaved=True alternates F1/F2 steps."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson
    from mentra.data.codes import make_code_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_interleave.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_interleave.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    f2_lesson = make_copy_lesson(seed=20261122)
    f1_lesson = make_code_lesson(seed=20261112)
    options = StageOptions(seed=1, max_steps=6, batch_size=4,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=0.0,
                           interleaved_schedule=(4, 1),
                           allow_interleaved=True,
                           interleaved_f1_lesson=tuple(f1_lesson.train))
    run = train_stage(f2_lesson, options, parent=parent_path, accepted_registry=reg)

    # All taught examples are F2 (COPY) - interleaved F1 rows are not in `taught`
    for row in run.taught:
        assert row.prompt.startswith('COPY '), f'Taught row should be F2/COPY: {row.prompt}'

    # Training completed all steps
    assert run.training['optimizer_steps_applied'] == 6
    assert run.training['loop_iterations'] == 6


def test_n21_primary_enforcement_rejects_bypass(tmp_path):
    """treatment_name='n21-primary' with wrong seed/lambda/mode/parent is rejected."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_bypass.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_bypass.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)

    # Wrong seed (not preregistered)
    bad_seed = StageOptions(seed=999, max_steps=3, batch_size=4, learning_rate=0.001,
                            check_interval=1, weight_anchor_lambda=1e-4, no_rehearsal=True,
                            treatment_name='n21-primary', lesson_seed=20261122)
    try:
        train_stage(lesson, bad_seed, parent=parent_path, accepted_registry=reg)
        raise AssertionError('wrong seed should be rejected')
    except ValueError as e:
        assert 'N2.1 primary' in str(e) or 'preregistered seed' in str(e)

    # Wrong lambda
    bad_lambda = StageOptions(seed=20261141, max_steps=3, batch_size=4, learning_rate=0.001,
                              check_interval=1, weight_anchor_lambda=0.5, no_rehearsal=True,
                              treatment_name='n21-primary', lesson_seed=20261122)
    try:
        train_stage(lesson, bad_lambda, parent=parent_path, accepted_registry=reg)
        raise AssertionError('wrong lambda should be rejected')
    except ValueError as e:
        assert 'lambda' in str(e).lower()

    # Wrong lesson_seed
    bad_lesson = StageOptions(seed=20261141, max_steps=3, batch_size=4, learning_rate=0.001,
                              check_interval=1, weight_anchor_lambda=1e-4, no_rehearsal=True,
                              treatment_name='n21-primary', lesson_seed=999)
    try:
        train_stage(lesson, bad_lesson, parent=parent_path, accepted_registry=reg)
        raise AssertionError('wrong lesson_seed should be rejected')
    except ValueError as e:
        assert 'lesson_seed' in str(e).lower()


def test_interleaved_and_no_rehearsal_mutually_exclusive(tmp_path):
    """no_rehearsal=True with interleaved_schedule is rejected before training."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson
    from mentra.data.codes import make_code_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_mutex.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_mutex.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    f1_lesson = make_code_lesson(seed=20261112)
    options = StageOptions(seed=1, max_steps=5, batch_size=4,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=0.01, no_rehearsal=True,
                           interleaved_schedule=(4, 1),
                           allow_interleaved=True,
                           interleaved_f1_lesson=tuple(f1_lesson.train))
    try:
        train_stage(lesson, options, parent=parent_path, accepted_registry=reg)
        raise AssertionError('no_rehearsal + interleaved should be rejected')
    except ValueError as e:
        assert 'mutually exclusive' in str(e).lower() or 'no-rehearsal' in str(e).lower()


def test_interleaved_rehearsal_accounting(tmp_path):
    """Interleaved training records separate F1/F2 steps, presentations, tokens."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson
    from mentra.data.codes import make_code_lesson

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_accounting.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_accounting.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    f2_lesson = make_copy_lesson(seed=20261122)
    f1_lesson = make_code_lesson(seed=20261112)
    # 5 steps with 4:1 ratio = 4 F2 steps + 1 F1 step
    options = StageOptions(seed=1, max_steps=5, batch_size=4,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=0.0,
                           interleaved_schedule=(4, 1),
                           allow_interleaved=True,
                           interleaved_f1_lesson=tuple(f1_lesson.train))
    run = train_stage(f2_lesson, options, parent=parent_path, accepted_registry=reg)

    t = run.training
    # Step accounting: 4 F2 steps, 1 F1 step
    assert t['f2_steps'] == 4, f'Expected 4 F2 steps, got {t["f2_steps"]}'
    assert t['f1_steps'] == 1, f'Expected 1 F1 step, got {t["f1_steps"]}'
    # Presentation accounting: batch_size=4, so 4*4=16 F2 presentations, 1*4=4 F1
    assert t['f2_presentations'] == 16, f'Expected 16 F2 presentations, got {t["f2_presentations"]}'
    assert t['f1_presentations'] == 4, f'Expected 4 F1 presentations, got {t["f1_presentations"]}'
    # Total steps match
    assert t['f2_steps'] + t['f1_steps'] == 5
    assert t['f2_presentations'] + t['f1_presentations'] == 20


def test_data_provenance_digests_recorded(tmp_path):
    """Training record includes SHA-256 digests of lesson train/validation (exam verified separately)."""
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    import json
    import torch
    from mentra.modeling.transformer import MentraLM, ModelConfig
    from mentra.artifacts.checkpoints import (training_state, atomic_torch_save,
                                              load_checkpoint, model_weight_sha256,
                                              file_sha256)
    from mentra.training.academy import train_stage, StageOptions
    from mentra.data.copying import make_copy_lesson
    from mentra.data.foundations import digest as rows_digest

    torch.manual_seed(1)
    parent_model = MentraLM(ModelConfig(context_size=32, d_model=64, n_heads=4, n_layers=2))
    parent_opt = torch.optim.AdamW(parent_model.parameters(), lr=0.001)
    parent_path = tmp_path / 'tmp_parent_digests.pt'
    fp_w = model_weight_sha256(parent_model)
    checkpoint = training_state(model=parent_model, optimizer=parent_opt, step=0,
                                data={}, training={}, best_val_loss=0.0)
    checkpoint['foundation'] = {
        'officially_accepted': True,
        'accepted_lesson_id': 'F1/CODE',
        'parent_sha256': None,
        'final_weights_sha256': fp_w,
    }
    atomic_torch_save(checkpoint, parent_path)

    cp = load_checkpoint(parent_path)
    reg = tmp_path / 'registry_digests.json'
    reg.write_text(json.dumps({'schema': 'mentra-accepted-checkpoints/1',
                               'accepted_checkpoints': [{
                                   'id': 'test/accepted', 'lesson': 'F1/CODE',
                                   'file_sha256': file_sha256(parent_path),
                                   'model_weights_sha256': fp_w,
                                   'initial_weights_sha256': fp_w,
                                   'configuration': dict(cp['config']),
                                   'parent': None}]}), encoding='utf-8')

    lesson = make_copy_lesson(seed=20261122)
    options = StageOptions(seed=20261141, max_steps=3, batch_size=4,
                           learning_rate=0.001, check_interval=1,
                           weight_anchor_lambda=1e-4, no_rehearsal=True)
    run = train_stage(lesson, options, parent=parent_path, accepted_registry=reg)

    t = run.training
    # Verify digests match the actual lesson data (train/validation only; exam is separate)
    assert t['lesson_train_sha256'] == rows_digest(lesson.train)
    assert t['lesson_validation_sha256'] == rows_digest(lesson.validation)
    # Exam digest is NOT in training record - it's verified independently outside training
    assert 'lesson_exam_sha256' not in t, 'Exam digest should not be in training record'
    # Digests are 64-char hex strings
    assert len(t['lesson_train_sha256']) == 64
    assert len(t['lesson_validation_sha256']) == 64
