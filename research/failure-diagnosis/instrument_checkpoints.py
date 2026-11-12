"""Measure memorisation, generalisation and forgetting on the archived checkpoints.

Re-measures the real artifacts (outside Git) with one consistent instrument:
`taught` (the lesson's teaching split), `held_out` (its unseen split), and
`prior` (every other public skill, on parent and child). Every split is scored
on aggregate and on the per-metric gate; every checkpoint is judged by the
readiness verdict and the failure classifier from **measured** facts only (real
termination count; answer key recomputed by an independent verifier, never the
stored key). It trains, promotes and accepts nothing.

    python research/failure-diagnosis/instrument_checkpoints.py [output.json]

Exits non-zero when an archived checkpoint is missing, so a silent
`available: false` cannot be mistaken for a successful run.
"""
import json
import sys
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import file_sha256, load_checkpoint, model_from_checkpoint
from mentra.data.foundations import Lesson, Row, make_lessons, oracle, routing_rows
from mentra.data.foundations import scaffold_answer
from mentra.evaluation.diagnosis import classify_failure
from mentra.evaluation.operations import qualifies, required_metric_values, score_operations
from mentra.evaluation.readiness import constant_label_accuracy, readiness_verdict

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'datasets' / 'academy' / 'remediation'
OUTPUT = REPO / 'output'
RESEARCH = REPO / 'research'
THRESHOLD = 0.95

PUBLIC_GATES = {'same': ('engine', 'copy_symbol', 'copy_sequence'),
                'position1': ('engine', 'copy_symbol', 'copy_sequence', 'symbol'),
                'position2': ('engine', 'copy_symbol', 'copy_sequence', 'symbol', 'position1')}
ROUTING_GATES = ('engine', 'copy_symbol', 'copy_sequence', 'symbol', 'combine', 'same',
                 'position1', 'position2', 'position3')

# (name, checkpoint, lesson); every public skill is measured on every checkpoint.
_TARGET_ROWS = [
    ('imported_same', 'output/imported/same-candidate.pt', 'same'),
    ('rebuild_position1', 'output/comparison-rebuild/position1-candidate.pt', 'position1'),
    ('rebuild_position2', 'output/comparison-rebuild/position2-candidate.pt', 'position2'),
    ('remediation_position1', 'output/first-position-remediation/position1-candidate.pt', 'position1'),
    ('remediation_position2', 'output/second-position-remediation/position2-candidate.pt', 'position2'),
] + [(f'routing_v4_seed{seed}', f'output/comparison-routing/v4/seed-{seed}/candidate.pt', 'routing')
     for seed in (80, 81, 82, 87)]
TARGETS = [(name, path, lesson, PUBLIC_GATES.get(lesson, ROUTING_GATES))
           for name, path, lesson in _TARGET_ROWS]
ALL_SKILLS = ('engine', 'copy_symbol', 'copy_sequence', 'symbol', 'combine', 'same',
              'position1', 'position2', 'position3')


def read_rows(name: str) -> tuple[Row, ...]:
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return tuple(Row(**json.loads(line)) for line in path.read_text(encoding='utf-8').splitlines())


def public_lessons() -> tuple:
    """The committed public splits, exactly as the archived protocols used them."""
    lessons = {
        'engine': Lesson('engine', read_rows('engine-train.jsonl'),
                         read_rows('engine-validation.jsonl'), (), 'finite mapping reproduction'),
        'copy_symbol': Lesson('copy_symbol', read_rows('copy_symbol-train.jsonl'),
                              read_rows('copy_symbol-validation.jsonl'), (), 'seen-symbol reproduction'),
        'copy_sequence': Lesson('copy_sequence', read_rows('copy_sequence-train.jsonl'),
                                read_rows('copy_sequence-validation.jsonl'), (), 'unseen length 2/3 copies'),
        'symbol': Lesson('symbol', read_rows('symbol-reproduction.jsonl'),
                         read_rows('symbol-reproduction.jsonl'), (), 'finite equality reproduction'),
        'combine': Lesson('combine', read_rows('combine-reproduction.jsonl'),
                          read_rows('combine-reproduction.jsonl'), (), 'finite Boolean reproduction'),
    }
    for name in ('same', 'position1', 'position2', 'position3'):
        lessons[name] = Lesson(name, read_rows(f'{name}-train.jsonl'),
                               read_rows(f'{name}-validation.jsonl'), (), f'{name} public split')
    same = lessons['same']
    positions = [lessons[f'position{index}'] for index in (1, 2, 3)]
    train_rows, train_groups = routing_rows(same.train,
                                            [row for lesson in positions for row in lesson.train])
    valid_rows, valid_groups = routing_rows(same.validation,
                                            [row for lesson in positions for row in lesson.validation])
    lessons['routing'] = Lesson('routing', train_rows, valid_rows, (),
                                'operation routing on conflicting operand pairs')
    return lessons, {'train': train_groups, 'validation': valid_groups}


def foundation_lessons() -> dict:
    """The original foundation ladder splits, including their held-out exams."""
    return {lesson.name: lesson for lesson in make_lessons()}


def split_audit(lessons: dict) -> dict:
    audit = {}
    for name, lesson in lessons.items():
        taught = {row.prompt for row in lesson.train}
        held_out = {row.prompt for row in lesson.validation}
        audit[name] = {'taught': len(taught), 'held_out': len(held_out),
                       'overlap': len(taught & held_out)}
    return audit


def independent_answer(prompt: str):
    """Recompute a prompt's answer from the prompt alone, never from the key."""
    for verifier in (scaffold_answer, oracle):
        try:
            return verifier(prompt)
        except (ValueError, IndexError, KeyError):
            continue
    return None


def oracle_rows(rows):
    """Return (verified rows, mismatches, unverified count) for one split."""
    verified, mismatches, unverified = [], [], 0
    for row in rows:
        answer = independent_answer(row.prompt)
        if answer is None:
            unverified += 1
            continue
        if answer != row.answer:
            mismatches.append({'prompt': row.prompt, 'stored': row.answer, 'recomputed': answer})
        verified.append(Row(row.prompt, answer))
    return tuple(verified), mismatches, unverified


def checkpoint_index(root: Path) -> dict:
    return {file_sha256(path): path for path in root.rglob('*.pt')}


def load_archived(relative: str):
    path = RESEARCH / relative
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def archived_training_index() -> dict:
    """Optimizer evidence for each archived candidate, keyed by candidate digest."""
    index = {}

    def record(digest, steps, changed):
        if digest:
            index[digest] = {'optimizer_steps_executed': steps,
                             'changed_parameter_tensors': changed}

    summary = load_archived('comparison-routing/summary.json')
    for row in (summary or {}).get('rows', []):
        record(row.get('candidate_sha256'), row.get('optimizer_steps_executed'),
               row.get('changed_parameter_tensors'))
    for relative in ('first-position-remediation/remediation-report.json',
                     'second-position-remediation/remediation-report.json',
                     'comparison-repair/results.json'):
        loaded = load_archived(relative)
        result = (loaded or {}).get('result', loaded or {})
        training = result.get('training', {})
        record(result.get('candidate_sha256'), training.get('optimizer_steps_executed'),
               training.get('changed_parameter_tensors'))
    for result in (load_archived('foundations/results.json') or {}).get('results', []):
        training = result.get('training', {})
        record(result.get('candidate_sha256'), training.get('optimizer_steps_executed'),
               training.get('changed_parameter_tensors'))
    return index


def load_model(path: Path):
    return model_from_checkpoint(load_checkpoint(path), torch.device('cpu'))


def score_split(model, lesson: Lesson, rows) -> dict:
    """Score one split overall and against the project's per-metric gate."""
    score = score_operations(model, list(rows))
    metrics = required_metric_values(lesson.name, score)
    failing = {key: value for key, value in metrics.items() if value < THRESHOLD}
    return {'accuracy': score['accuracy'], 'correct': score['correct'],
            'total': score['total'], 'terminated': score['terminated'],
            'termination_rate': score['termination_rate'],
            'qualifies': qualifies(lesson.name, score),
            'failing_metrics': failing,
            'per_answer': score.get('per_answer', {})}


def group_accuracy(model, groups) -> float:
    """Fraction of conflicting pairs answered correctly on both sides."""
    if not groups:
        return 1.0
    return sum(score_operations(model, list(group))['correct'] == len(group)
               for group in groups) / len(groups)


def lineage_root(digest, index, metadata_cache):
    """Walk the parent chain to the oldest *surviving* checkpoint of a lineage."""
    root, current, seen = digest, digest, set()
    while current and current in index and current not in seen:
        seen.add(current)
        root = current
        digest = index[current]
        metadata = metadata_cache.setdefault(root, load_checkpoint(digest).get('foundation') or {})
        current = metadata.get('parent_sha256')
    return root


def measure(relative: str, lesson_name: str, prior_names, lessons: dict, groups: dict,
            foundations: dict, index: dict, training_index: dict,
            parent_scores: dict, metadata_cache: dict) -> dict:
    path = REPO / relative
    if not path.is_file():
        return {'checkpoint': relative, 'available': False}
    checkpoint = load_checkpoint(path)
    metadata = checkpoint.get('foundation') or {}
    model = load_model(path)
    lesson = lessons[lesson_name]
    digest = file_sha256(path)
    parent_sha = metadata.get('parent_sha256')
    parent_path = index.get(parent_sha)
    parent_model = load_model(parent_path) if parent_path else None
    taught = score_split(model, lesson, lesson.train)
    held_out = score_split(model, lesson, lesson.validation)
    if lesson_name == 'routing':
        held_out['group_accuracy'] = group_accuracy(model, groups['validation'])
    # The taught answers are re-keyed by an independent verifier, so the
    # oracle check cannot be satisfied by the stored answer key.
    taught_oracle_rows, taught_mismatches, taught_unverified = oracle_rows(lesson.train)
    taught_oracle = score_split(model, lesson, taught_oracle_rows)
    oracle_verified = taught_unverified == 0 and not taught_mismatches
    retention, drops = {}, []
    for prior in ALL_SKILLS:
        if prior == lesson_name:
            continue
        prior_lesson = lessons[prior]
        after = score_split(model, prior_lesson, prior_lesson.validation)
        before = (score_split(parent_model, prior_lesson, prior_lesson.validation)['accuracy']
                  if parent_model is not None else None)
        record = {'after': after['accuracy'], 'before': before,
                  'after_qualifies': after['qualifies'],
                  'after_failing_metrics': after['failing_metrics'],
                  'gated_by_own_protocol': prior in prior_names}
        if before is not None:
            record['established_before'] = before >= THRESHOLD
            record['drop'] = before - after['accuracy']
            drops.append({'skill': prior, 'before': before, 'after': after['accuracy'],
                          'established': before >= THRESHOLD})
        retention[prior] = record
    # The prior-skill inventory is derived from the measured parent: the skills
    # the parent had mastered are the ones this attempt could have lost. The
    # archive contains no promoted student, so this is a mastery inventory and
    # is labelled as such. Skills the parent never mastered are historical and
    # can never be reported as forgotten.
    established = sorted(record['skill'] for record in drops if record['established'])
    never = sorted(record['skill'] for record in drops if not record['established'])
    inventory_records = [record for record in drops if record['established']]
    root_digest = lineage_root(digest, index, metadata_cache)
    root_scores = parent_scores.get(root_digest, {})
    historical = [{'skill': skill,
                   'established_at_lineage_root': (None if root_scores.get(skill) is None
                                                   else root_scores[skill] >= THRESHOLD),
                   'note': ('never mastered at the parent checkpoint'
                            if root_scores.get(skill) is None or root_scores[skill] < THRESHOLD
                            else 'mastered earlier in the lineage and lost before this attempt')}
                  for skill in never]
    training_worked = (metadata.get('initial_weights_sha256') != metadata.get('final_weights_sha256')
                       if metadata else None)
    verdict = classify_failure(training_worked=training_worked,
                               taught=taught, held_out=held_out,
                               accepted_skills=established if parent_model is not None else None,
                               retention_drops=inventory_records, historical_skills=historical,
                               retention_measured=parent_model is not None,
                               inventory_source=('skills mastered at the measured parent checkpoint '
                                                 f'{parent_sha}' if parent_model is not None
                                                 else 'no surviving parent checkpoint'))
    readiness = None
    archived_training = training_index.get(digest)
    if archived_training and archived_training.get('optimizer_steps_executed'):
        steps = archived_training['optimizer_steps_executed']
        readiness = readiness_verdict(
            training={'optimizer_steps_applied': steps, 'loop_iterations': steps,
                       'changed_parameter_tensors': archived_training.get(
                           'changed_parameter_tensors', 1 if training_worked else 0),
                       'first_answer_loss': None, 'final_answer_loss': None},
            teaching={'accuracy': taught['accuracy'], 'total': taught['total'],
                      'terminated': taught['terminated'],
                      'termination_rate': taught['termination_rate']},
            teaching_oracle={'accuracy': taught_oracle['accuracy'],
                             'total': taught_oracle['total'],
                             'terminated': taught_oracle['terminated'],
                             'termination_rate': taught_oracle['termination_rate']},
            exam={'accuracy': held_out['accuracy'], 'total': held_out['total'],
                  'terminated': held_out['terminated'],
                  'termination_rate': held_out['termination_rate']},
            baseline_accuracy=constant_label_accuracy(lesson.validation),
            # The archived runs have no loss history, so the loss check is unverified.
            loss_evidence_available=False, teaching_oracle_verified=oracle_verified)
    foundation_scores = {}
    for name, foundation in foundations.items():
        rows = foundation.exam or foundation.validation
        foundation_scores[name] = score_split(model, foundation, rows)
    return {
        'checkpoint': relative, 'available': True, 'file_sha256': digest,
        'weights_sha256': metadata.get('final_weights_sha256'),
        'lesson': lesson_name, 'officially_accepted': metadata.get('officially_accepted'),
        'parent_sha256': parent_sha, 'parent_available': parent_path is not None,
        'parent_path': str(parent_path.relative_to(REPO)) if parent_path else None,
        'lineage_root_sha256': root_digest,
        'archived_development_pass': metadata.get('development_pass'),
        'training_worked': training_worked, 'taught': taught,
        'taught_oracle': {**taught_oracle, 'key_mismatches': taught_mismatches,
                          'unverified_rows': taught_unverified,
                          'independently_verified': oracle_verified},
        'held_out': held_out, 'retention': retention,
        'foundation_ladder_exams': foundation_scores,
        'diagnosis': verdict, 'readiness_verdict': readiness,
    }


def parent_score_table(index: dict, lessons: dict, metadata_cache: dict, needed: set) -> dict:
    """Measured per-skill accuracy of every checkpoint that serves as a parent."""
    scores = {}
    for digest in sorted(needed):
        path = index.get(digest)
        if path is None:
            continue
        model = load_model(path)
        scores[digest] = {skill: score_split(model, lessons[skill], lessons[skill].validation)['accuracy']
                          for skill in ALL_SKILLS}
    return scores


def required_parents(index: dict, metadata_cache: dict) -> set:
    """Digests of every surviving checkpoint that is a parent of a target."""
    needed = set()
    for _, relative, _, _ in TARGETS:
        path = REPO / relative
        if not path.is_file():
            continue
        digest = file_sha256(path)
        metadata = metadata_cache.setdefault(digest, load_checkpoint(path).get('foundation') or {})
        parent = metadata.get('parent_sha256')
        if parent and parent in index:
            needed.add(parent)
    return needed


def main(target: Path) -> dict:
    torch.set_num_threads(2)
    lessons, groups = public_lessons()
    foundations = foundation_lessons()
    index = checkpoint_index(OUTPUT)
    training_index = archived_training_index()
    metadata_cache: dict = {}
    parent_scores = parent_score_table(index, lessons, metadata_cache,
                                       required_parents(index, metadata_cache))
    missing = []
    results = []
    for name, relative, lesson_name, prior in TARGETS:
        record = measure(relative, lesson_name, prior, lessons, groups, foundations, index,
                         training_index, parent_scores, metadata_cache)
        record['name'] = name
        results.append(record)
        if not record.get('available'):
            missing.append(relative)
            continue
        diagnosis = record.get('diagnosis', {})
        print(json.dumps({
            'checkpoint': name, 'lesson': lesson_name, 'state': diagnosis.get('state'),
            'readiness': (record.get('readiness_verdict') or {}).get('state'),
            'taught': record.get('taught', {}).get('accuracy'),
            'held_out': record.get('held_out', {}).get('accuracy'),
            'held_out_qualifies': record.get('held_out', {}).get('qualifies'),
            'archived_pass': record.get('archived_development_pass'),
            'inventory': (diagnosis.get('accepted_skill_inventory') or {}).get('skills'),
            'regressed': [(item['skill'], round(item['before'], 4), round(item['after'], 4))
                          for item in diagnosis.get('regressed_skills', [])],
        }), flush=True)
    report = {'split_audit': split_audit(lessons),
              'foundation_audit': split_audit(foundations),
              'parent_scores': parent_scores,
              'results': results,
              'instrument': 'research/failure-diagnosis/instrument_checkpoints.py',
              'note': ('read-only diagnosis of artifacts that already existed; no training, '
                       'no promotion, no acceptance. Every checkpoint records '
                       'officially_accepted=false: the archive contains no promoted student, '
                       'so the prior-skill inventory used here is a mastery inventory '
                       'derived from the measured parent checkpoint.')}
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if missing:
        print('missing checkpoints: ' + ', '.join(missing), file=sys.stderr)
        sys.exit(2)
    return report


if __name__ == '__main__':
    destination = (Path(sys.argv[1]) if len(sys.argv) > 1
                   else Path('research/failure-diagnosis/instrument.json'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    main(destination)
