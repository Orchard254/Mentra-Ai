"""Bounded Academy lesson/control experiment on existing accepted neural weights."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import atomic_json, load, restore_model
from ..curriculum.academy import AcademyPlan, qualify
from ..curriculum.planner import RetentionPolicy, accepted, ledger_lock, record_decision
from ..data.academy import AcademyCorpus
from ..data.documents import STAGES, validate_documents
from ..evaluation.academy import assert_unseen, evaluate_probes, load_probes, practice_report
from ..inference.language import sample
from ..tokenization.bpe import ByteBPE
from .continuation import retention_metrics
from .language import LanguageOptions, train


def run_academy(corpus: AcademyCorpus, prior: list[dict], tokenizer: ByteBPE,
                plan: AcademyPlan, probes_path: str | Path, ledger: str | Path,
                output: str | Path, *, corrective_feedback: dict | None = None, device: str = 'cpu', snapshot_directory: str | Path | None = None) -> dict:
    plan.validate_sources(corpus)
    probes = load_probes(probes_path, plan.probes_sha256)
    records = validate_documents(prior + corpus.records)
    assert_unseen(probes, records, tokenizer)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with ledger_lock(ledger) as directory:
        parent = accepted(directory)
        if parent['checkpoint_sha256'] != plan.parent_sha256 or tokenizer.sha256 != plan.tokenizer_sha256:
            raise ValueError('Academy plan does not match the accepted checkpoint/frozen tokenizer')
        state = load(parent['checkpoint'], expected_sha256=plan.parent_sha256)
        available = {d['id']: d['sha256'] for d in records}
        if any(available.get(r[0]) != r[1] for r in state['sources']['receipts']):
            raise ValueError('previous accepted lesson source missing or altered')
        exposed = state.get('curriculum_exposure', state['protocol']['stages'])
        if STAGES.index(plan.stage) > max(STAGES.index(stage) for stage in exposed) + 1:
            raise ValueError('Academy lesson skips native exposure prerequisites')
        if plan.lesson_id == state['lesson_id']:
            raise ValueError('Academy lesson ID must be new')
        teaching_ids = plan.teaching_ids
        if plan.mode == 'correction':
            if corrective_feedback is None:
                raise ValueError('corrective teaching requires verified TRAIN-practice feedback')
            if corrective_feedback.get('weights_sha256') != state['weights_sha256']:
                raise ValueError('corrective feedback is not from the current accepted student')
            teaching_ids = corpus.correction_sources(corrective_feedback, plan.safe_corrective_practice,
                                                     plan.teaching_ids, plan.stage)
        elif corrective_feedback is not None:
            raise ValueError('corrective feedback requires an explicit correction-mode plan')
        prior_train = {r[0] for r in state['sources']['receipts'] if r[2] == 'train'}
        if plan.mode == 'new-lesson' and set(teaching_ids) & prior_train:
            raise ValueError('new Academy lesson repeats prior training sources; declare correction mode')
        retention_ids = tuple(sorted({r[0] for r in state['sources']['receipts'] if r[2] == 'development'}))
        parent_model = restore_model(state, device=device)
        prior_metrics = retention_metrics(parent_model, records, tokenizer, retention_ids, plan.length)
        # Store a complete contract BEFORE observing the examination or doing any updates.
        atomic_json({'schema': 'mentra-academy-preregistration-v1', 'plan': asdict(plan),
                     'plan_sha256': plan.sha256, 'corpus_sha256': corpus.sha256, 'parent': parent,
                     'teaching_ids': teaching_ids, 'control_ids': plan.control_ids,
                     'probe_sha256': plan.probes_sha256, 'replay_percent': 15,
                     'retention_policy': parent['policy'], 'optimizer_reset': True,
                     'no_development_or_examination_teaching': True}, output / 'preregistration.json')
        before = evaluate_probes(parent_model, tokenizer, probes, plan.probes_sha256, max_new_tokens=plan.max_new_tokens)
        retention_samples_before = [sample(parent_model, tokenizer, prompt, max_new_tokens=8)
                                    for prompt in ('The', 'A small bird', 'In the morning')]
        practice_before = practice_report(parent_model, tokenizer, corpus, teaching_ids, plan.stage)
        atomic_json(before, output / 'before.json')
        atomic_json(practice_before, output / 'practice-before.json')

        def teach(identities: tuple[str, ...], label: str):
            old_ids = tuple(sorted(prior_train - set(identities)))
            if not old_ids:
                raise ValueError('Academy continuation requires prior rehearsal sources')
            origin = {**state, 'replay_ids': old_ids, 'retention_ids': retention_ids,
                      'parent': {'sha256': parent['checkpoint_sha256'], 'weights_sha256': parent['weights_sha256'],
                                 'lesson_id': state['lesson_id'], 'path': parent['checkpoint']}}
            options = LanguageOptions(total_steps=plan.steps, sequence_length=plan.length,
                                      eval_every=plan.steps, stages=(plan.stage,), training_ids=identities,
                                      lesson_id=plan.lesson_id + ('/control' if label == 'control' else ''),
                                      profile=state['config']['profile'], max_runtime_seconds=plan.max_runtime_seconds, device=device)
            report = train(records, tokenizer, output / label, options, _continuation=origin,
                           snapshot_directory=Path(snapshot_directory) / label if snapshot_directory else None)
            child = load(report['checkpoint'])
            if child['initial_weights_sha256'] != state['weights_sha256']:
                raise ValueError('Academy arm did not inherit exact accepted parent weights')
            presentations = plan.steps * plan.length
            if child['replay_presented'] != presentations * 15 // 100 or child['new_presented'] + child['replay_presented'] != presentations:
                raise ValueError('Academy arm token/rehearsal accounting mismatch')
            model = restore_model(child, device=device)
            assessment = evaluate_probes(model, tokenizer, probes, plan.probes_sha256, max_new_tokens=plan.max_new_tokens)
            metrics = retention_metrics(model, records, tokenizer, retention_ids, plan.length)
            atomic_json(assessment, output / (label + '-examination.json'))
            return report, child, model, assessment, metrics

        # Both arms fork the SAME accepted weights. No new/scratch student or reset.
        control_run, control_state, _, control, control_retention = teach(plan.control_ids, 'control')
        focus_run, focus_state, focus_model, after, after_retention = teach(teaching_ids, 'candidate')
        qualification = qualify(plan, before, after, control)
        decision = record_decision(directory, focus_run['checkpoint'], focus_state,
                                   before=prior_metrics, after=after_retention,
                                   policy=RetentionPolicy(**parent['policy']), parent=parent, qualification=qualification)
        practice_after = practice_report(focus_model, tokenizer, corpus, teaching_ids, plan.stage)
        result = {'schema': 'mentra-academy-experiment-v1', 'plan_sha256': plan.sha256,
                  'parent': parent, 'before': before, 'after': after, 'unrelated_control': control,
                  'controls': {'unchanged_parent': before['first_answer_accuracy'],
                               'majority_label_accuracy': max(sum(p['answer'] == a for p in probes) for a in {p['answer'] for p in probes}) / len(probes),
                               'matched_steps_and_tokens': True, 'control_parent_sha256': control_state['parent']['sha256']},
                  'retention_before': prior_metrics, 'retention_after': after_retention,
                  'control_retention': control_retention,
                  'retention_samples_before': retention_samples_before,
                  'retention_samples_after': [sample(focus_model, tokenizer, prompt, max_new_tokens=8)
                                              for prompt in ('The', 'A small bird', 'In the morning')],
                  'candidate_training': focus_run,
                  'control_training': control_run, 'qualification': qualification, 'decision': decision,
                  'practice_before': practice_before, 'practice_after': practice_after,
                  'accepted_checkpoint': accepted(directory)['checkpoint'], 'rollback': decision['status'] == 'rejected',
                  'limitations': ['single deterministic seed and public preregistered diagnostic, not sealed confirmation',
                                  'first-answer accuracy is narrower than complete response quality',
                                  'previous V2 acceptance was loss-based development, not certified grammatical skills',
                                  'lower training loss alone is not evidence of understanding']}
        if file_sha256(parent['checkpoint']) != parent['checkpoint_sha256'] or tokenizer.sha256 != plan.tokenizer_sha256:
            raise ValueError('baseline checkpoint or frozen tokenizer was changed')
        atomic_json(result, output / 'report.json')
        atomic_json(practice_after, output / 'practice-after.json')
        return result
