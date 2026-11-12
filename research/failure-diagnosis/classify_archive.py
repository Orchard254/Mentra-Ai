"""Classify every archived attempt by *which gate* failed and why.

The archived protocols recorded one verdict per attempt. This script reads the
archived evidence and counts, for the whole population of recorded attempts:

* how many attempts failed at all;
* whether the failure was in the **new** skill or in a **previously taught**
  skill;
* whether the failing skill had ever been mastered at the parent - read from
  the *measured* parent checkpoint when that parent still exists, and reported
  as unknown when it does not, so a skill that was never mastered is never
  confused with one that was lost;
* whether the shortfall was a single example inside a 16-row category, which
  is the denominator problem the routing report itself flagged;
* whether the optimizer ever failed to move the weights.

Read-only: it opens archived JSON evidence and writes a summary.

    python research/failure-diagnosis/classify_archive.py [output.json]

Without an argument the committed evidence file is rewritten; pass a path to
write elsewhere and keep the committed copy.
"""
import json
import re
import sys
from pathlib import Path

from mentra.evaluation.operations import required_metric_values

REPO = Path(__file__).resolve().parents[2]
RESEARCH = REPO / 'research'
THRESHOLD = 0.95

METRIC = re.compile(r'^(?P<skill>[^.]+)\.(?P<metric>.+):(?P<value>[0-9.]+)<(?P<threshold>[0-9.]+)$')
# The parent of every routing run, recorded in research/comparison-routing/run.py.
ROUTING_PARENT_SHA = '7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6'


def load(relative: str):
    path = RESEARCH / relative
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def parent_scores() -> dict:
    """Measured per-skill accuracy of every parent checkpoint that still exists."""
    instrument = load('failure-diagnosis/instrument.json')
    if not instrument:
        return {}
    return instrument.get('parent_scores', {})


def parse_reasons(reasons):
    """Split archived failure reasons into skill, metric, value and threshold."""
    parsed = []
    for reason in reasons:
        match = METRIC.match(reason)
        if match:
            parsed.append({'reason': reason, 'skill': match.group('skill'),
                           'metric': match.group('metric'),
                           'value': float(match.group('value')),
                           'threshold': float(match.group('threshold')),
                           'kind': 'metric'})
        elif reason.endswith(':does_not_qualify'):
            parsed.append({'reason': reason, 'skill': reason.split(':')[0],
                           'metric': 'qualifies', 'value': None, 'threshold': None,
                           'kind': 'does_not_qualify'})
        elif reason == 'position1:new_skill':
            parsed.append({'reason': reason, 'skill': 'position1', 'metric': 'new_skill',
                           'value': None, 'threshold': None, 'kind': 'new_skill'})
        else:
            parsed.append({'reason': reason, 'skill': None, 'metric': None,
                           'value': None, 'threshold': None, 'kind': 'other'})
    return parsed


def single_example_shortfall(item):
    """True when one wrong answer inside a 16-row category caused the failure."""
    if item['kind'] != 'metric' or item['value'] is None or item['threshold'] is None:
        return False
    if item['threshold'] < 1.0:
        return False
    return abs(item['value'] - 15 / 16) < 1e-6


def classify_attempt(attempt: dict, parents: dict) -> dict:
    """Classify one attempt, using measured parent scores where they exist."""
    new_skill = attempt.get('new_skill')
    parsed = parse_reasons(attempt.get('failing', []))
    new_skill_failures = [item for item in parsed
                          if item['skill'] == new_skill
                          and item['kind'] in ('metric', 'does_not_qualify')]
    prior_failures = [item for item in parsed
                      if item['skill'] and item['skill'] != new_skill
                      and item['kind'] in ('metric', 'does_not_qualify')]
    parent = parents.get(attempt.get('parent_sha256'))
    never_mastered = []
    established = []
    unknown_parent = []
    for item in prior_failures:
        skill = item['skill']
        if parent is None:
            unknown_parent.append(skill)
        elif parent.get(skill, 0.0) < THRESHOLD:
            never_mastered.append(skill)
        else:
            established.append(skill)
    shortfall = [item for item in parsed if single_example_shortfall(item)]
    changed = attempt.get('changed_parameter_tensors')
    if changed is None:
        training_worked = None
    else:
        training_worked = changed > 0
    if training_worked is None:
        cause = 'training_evidence_missing'
    elif not training_worked:
        cause = 'failed_training'
    elif new_skill_failures and not prior_failures:
        cause = 'new_skill_not_generalized'
    elif prior_failures and not new_skill_failures:
        cause = 'prior_skill_failed'
    elif prior_failures and new_skill_failures:
        cause = 'both_new_and_prior_skill_failed'
    else:
        cause = 'unclassified'
    return {
        'attempt': attempt.get('label'),
        'new_skill': new_skill,
        'passed': attempt.get('passed'),
        'cause': cause,
        'new_skill_failures': [item['reason'] for item in new_skill_failures],
        'prior_skill_failures': [item['reason'] for item in prior_failures],
        'prior_skills_never_mastered': sorted(set(never_mastered)),
        'prior_skills_established_at_parent': sorted(set(established)),
        'prior_skills_parent_unknown': sorted(set(unknown_parent)),
        'parent_measured': parent is not None,
        'single_example_shortfall': bool(shortfall),
        'shortfall_reasons': [item['reason'] for item in shortfall],
        'optimizer_steps': attempt.get('optimizer_steps_executed'),
        'changed_parameter_tensors': changed,
        'training_worked': training_worked,
    }


def routing_attempts():
    summary = load('comparison-routing/summary.json')
    if not summary:
        return []
    attempts = []
    for row in summary['rows']:
        attempts.append({
            'label': f"routing {row['variant']} seed {row['seed']}",
            'new_skill': 'routing',
            'parent_sha256': ROUTING_PARENT_SHA,
            'failing': row.get('failing', []),
            'passed': row.get('passed'),
            'changed_parameter_tensors': row.get('changed_parameter_tensors'),
            'optimizer_steps_executed': row.get('optimizer_steps_executed'),
            'new_skill_accuracy': row.get('routing_accuracy'),
            'group_accuracy': row.get('routing_group_accuracy'),
        })
    return attempts


def rebuild_attempts():
    arms = load('comparison-rebuild/arms-summary.json')
    if not arms:
        return []
    attempts = []
    for arm in arms['arms']:
        failing = [f'{lesson}:does_not_qualify' for lesson in arm.get('failed_boundary_lessons', [])]
        attempts.append({
            'label': f"rebuild {arm['arm']} seed {arm['seed']}",
            'new_skill': 'position1',
            'parent_sha256': arm.get('parent_sha256'),
            'failing': failing,
            'passed': arm.get('combined_gate_passed'),
            'new_skill_accuracy': arm.get('new_skill_accuracy'),
            'new_skill_qualifies': arm.get('new_skill_qualifies'),
        })
    return attempts


def remediation_attempts():
    attempts = []
    for relative, lesson in (('first-position-remediation/remediation-report.json', 'position1'),
                             ('second-position-remediation/remediation-report.json', 'position2')):
        report = load(relative)
        if not report:
            continue
        protocol = report.get('protocol', {})
        result = report.get('result', {})
        training = result.get('training', {})
        failing = []
        for skill, score in result.get('retention', {}).items():
            for metric, value in required_metric_values(skill, score).items():
                if value < THRESHOLD:
                    failing.append(f'{skill}.{metric}:{value:.4f}<0.9500')
        attempts.append({
            'label': f'remediation {lesson}',
            'new_skill': lesson,
            'parent_sha256': protocol.get('parent_sha256'),
            'failing': failing,
            'passed': result.get('passed'),
            'changed_parameter_tensors': training.get('changed_parameter_tensors'),
            'optimizer_steps_executed': training.get('optimizer_steps_executed'),
            'new_skill_accuracy': result.get('validation', {}).get('accuracy'),
        })
    return attempts


def repair_attempt():
    report = load('comparison-repair/results.json')
    if not report:
        return []
    training = report.get('training', {})
    failing = []
    for category, score in report.get('negative_positions', {}).items():
        if score.get('accuracy', 1.0) < THRESHOLD:
            failing.append(f'same.cohort:{category}:{score["accuracy"]:.4f}<0.9500')
    attempts = [{
        'label': 'comparison repair (SAME, length-3)',
        'new_skill': 'same',
        'parent_sha256': report.get('protocol', {}).get('parent_sha256'),
        'failing': failing,
        'passed': report.get('status') == 'development_pass',
        'changed_parameter_tensors': training.get('changed_parameter_tensors'),
        'optimizer_steps_executed': training.get('optimizer_steps_executed'),
        'new_skill_accuracy': report.get('exam', {}).get('accuracy'),
        'selected_training_loss': training.get('selected_training_loss'),
        'selected_validation_loss': training.get('selected_validation_loss'),
    }]
    return attempts


def foundations_attempts():
    report = load('foundations/results.json')
    if not report:
        return []
    attempts = []
    for result in report.get('results', []):
        training = result.get('training', {})
        exam = result.get('exam', {})
        failing = []
        if exam.get('accuracy', 1.0) < THRESHOLD:
            failing.append(f"{result['lesson']}.accuracy:{exam.get('accuracy', 0.0):.4f}<0.9500")
        for cohort, score in (exam.get('negative_positions') or {}).items():
            if score.get('accuracy', 1.0) < THRESHOLD:
                failing.append(f"{result['lesson']}.cohort:{cohort}:"
                               f"{score['accuracy']:.4f}<0.9500")
        for label, counts in (exam.get('per_answer') or {}).items():
            if counts.get('total') and counts['correct'] / counts['total'] < THRESHOLD:
                failing.append(f"{result['lesson']}.class:{label}:"
                               f"{counts['correct'] / counts['total']:.4f}<0.9500")
        attempts.append({
            'label': f"foundation {result['lesson']}",
            'new_skill': result['lesson'],
            # The foundation ladder's intermediate parents are no longer on disk.
            'parent_sha256': result.get('parent_sha256'),
            'failing': failing,
            'passed': result.get('development_pass'),
            'changed_parameter_tensors': training.get('changed_parameter_tensors'),
            'optimizer_steps_executed': training.get('optimizer_steps_executed'),
            'new_skill_accuracy': exam.get('accuracy'),
        })
    return attempts


def main(target: Path) -> dict:
    parents = parent_scores()
    attempts = []
    for group in (routing_attempts(), rebuild_attempts(), remediation_attempts(),
                  repair_attempt(), foundations_attempts()):
        for attempt in group:
            attempts.append(classify_attempt(attempt, parents))
    failures = [item for item in attempts if not item['passed']]
    measured = [item for item in failures if item['parent_measured']]
    summary = {
        'attempts_recorded': len(attempts),
        'attempts_failed': len(failures),
        'causes': {},
        'failures_in_new_skill': sum(1 for item in failures if item['new_skill_failures']),
        'failures_only_in_prior_skills': sum(1 for item in failures
                                             if item['prior_skill_failures']
                                             and not item['new_skill_failures']),
        'failures_with_measured_parent': len(measured),
        'failures_in_never_mastered_skills': sum(1 for item in measured
                                                 if item['prior_skills_never_mastered']),
        'failures_in_established_skills': sum(1 for item in measured
                                              if item['prior_skills_established_at_parent']),
        'failures_with_unknown_parent': sum(1 for item in failures
                                            if not item['parent_measured']),
        'failures_by_single_example_shortfall': sum(1 for item in failures
                                                    if item['single_example_shortfall']),
        'attempts_without_optimizer_updates': sum(1 for item in attempts
                                                  if item['training_worked'] is False),
        'attempts_without_recorded_optimizer_evidence': sum(
            1 for item in attempts if item['training_worked'] is None),
        'measured_parent_checkpoints': sorted(parents),
    }
    for item in failures:
        summary['causes'][item['cause']] = summary['causes'].get(item['cause'], 0) + 1
    report = {'summary': summary, 'attempts': attempts,
              'measured_parent_scores': parents,
              'note': ('read-only classification of archived evidence; no new training, '
                       'no promotion, no acceptance')}
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return report


if __name__ == '__main__':
    # The output path is optional; without it the committed evidence file is
    # rewritten, so a reviewer who wants to keep the old one must pass a path.
    destination = (Path(sys.argv[1]) if len(sys.argv) > 1
                   else Path(__file__).resolve().parents[0] / 'archive-classification.json')
    main(destination)
