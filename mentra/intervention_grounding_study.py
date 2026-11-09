"""Teacher-only synthetic worlds for assessing intervention-grounded transfer.

The student imports only `intervention_grounding`, source/target concept
learners and their prediction interfaces. Hidden sensor maps, latent states,
teacher target laws and fresh-test labels remain in THIS study driver only.
"""
from __future__ import annotations
import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from time import perf_counter

from mentra.intervention_grounding import InterventionGrounder
from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_reuse import FrozenSource
from mentra.concept_graph import ConceptGraph, FrozenDerived

VERSION = 'MENTRA_GROUNDED_TRANSFER_V1_20261109'
DEV_SEEDS = (9121, 9122, 9123)
FRESH_SEEDS = (9421, 9422, 9423, 9424, 9425)
N_ACTIONS = 8
N_SENSORS = 26
CALIB_PAIRS_PER_ACTION = 32
READS = 5
SOURCE_ROWS = 80
TARGET_ROWS = 64
HOLDOUT_ROWS = 112
FEATURES = tuple(f'action_effect_{i}' for i in range(N_ACTIONS))


def _stable_rng(*parts):
    salt = '|'.join(map(str, (VERSION, *parts)))
    return Random(int.from_bytes(sha256(salt.encode()).digest(), 'big'))


class HiddenSensorWorld:
    """Only the experiment teacher can instantiate this hidden world."""
    def __init__(self, seed, room):
        self.seed, self.room = seed, room
        rng = _stable_rng('layout', seed, room)
        self.positions = list(range(N_SENSORS))
        rng.shuffle(self.positions)
        self.mapping = tuple(tuple((self.positions[a * 3 + j], bool(rng.getrandbits(1)))
                                   for j in range(3)) for a in range(N_ACTIONS))
        self.mask = {sensor: (a, positive)
                     for a, group in enumerate(self.mapping) for sensor, positive in group}
        self.distractors = tuple(j for j in range(N_SENSORS) if j not in self.mask)
        assert len(self.distractors) == 2

    def sense(self, latent, event):
        if type(latent) is not tuple or len(latent) != N_ACTIONS:
            raise ValueError('INVALID_TEACHER_LATENT')
        rng = _stable_rng('sensor', self.seed, self.room, event)
        readings = []
        for j in range(N_SENSORS):
            if j in self.mask:
                a, polarity = self.mask[j]
                underlying = latent[a] if polarity else not latent[a]
            else:
                underlying = bool(rng.getrandbits(1))
            flip = rng.random() < 0.08
            readings.append(bool(underlying) != bool(flip))
        return tuple(readings)

    def transition(self, action, index):
        rng = _stable_rng('base-state', self.seed, self.room, action, index)
        bits = tuple(bool(rng.getrandbits(1)) if a != action else False
                     for a in range(N_ACTIONS))
        after = list(bits)
        after[action] = True
        return (self.sense(bits, ('before', action, index)),
                self.sense(tuple(after), ('after', action, index)))

    def measure(self, latent, tag):
        return tuple(self.sense(latent, ('object', tag, k)) for k in range(READS))


def split(seed):
    if type(seed) is not int or seed not in DEV_SEEDS + FRESH_SEEDS:
        raise ValueError('SEED_NOT_REGISTERED')
    universe = tuple(product((False, True), repeat=N_ACTIONS))
    ordered = sorted(universe, key=lambda state: sha256(
        (f'{VERSION}|heldout|{seed}|'+''.join(str(int(v)) for v in state)).encode()).hexdigest())
    a = tuple(ordered[:SOURCE_ROWS])
    b = tuple(ordered[SOURCE_ROWS:SOURCE_ROWS + TARGET_ROWS])
    c = tuple(ordered[SOURCE_ROWS + TARGET_ROWS:])
    if (len(c) != HOLDOUT_ROWS or len(set(a + b + c)) != 256):
        raise AssertionError('LATENT_SPLIT_OVERLAP')
    return a, b, c


def source_teacher(latent):
    return bool(latent[0] ^ latent[1] ^ latent[2])


def target_teacher(latent):
    return source_teacher(latent) != bool(latent[3])


def calibrate(world, scramble=False):
    model = InterventionGrounder()
    for action in range(N_ACTIONS):
        for index in range(CALIB_PAIRS_PER_ACTION):
            before, after = world.transition(action, index)
            model.observe_transition((action + 1) % N_ACTIONS if scramble else action,
                                     before, after)
    model.finish()
    return model


def _measure(world, grounder, latent, event, **opts):
    return grounder.decode(world.measure(latent, event), **opts)


def _score(predictions, true_labels):
    if len(predictions) != len(true_labels):
        raise AssertionError('INCOMPLETE_SCORE')
    covered = sum(type(v) is bool for v in predictions)
    correct = sum(p == y for p, y in zip(predictions, true_labels) if type(p) is bool)
    return {'correct': correct, 'covered': covered, 'n': len(true_labels),
            'mastered': correct == covered == len(true_labels)}


def run_seed(seed):
    start = perf_counter()
    a, b, test_states = split(seed)
    source_world = HiddenSensorWorld(seed, 'source')
    target_world = HiddenSensorWorld(seed, 'target')
    new_world = HiddenSensorWorld(seed, 'new_sensors')
    s_ground = calibrate(source_world)
    t_ground = calibrate(target_world)
    n_ground = calibrate(new_world)
    wrong_ground = calibrate(new_world, scramble=True)
    source = EvolvingConcept('source_parity', FEATURES)
    for i, latent in enumerate(a):
        source.observe(_measure(source_world, s_ground, latent, ('source', i)), source_teacher(latent))
    frozen = FrozenSource(source)
    target = ConceptGraph('reused_new_rule', (frozen,))
    scratch = StreamingConceptComposer('from_raw_factors', FEATURES,
                                       max_arity=4, min_context_support=2, min_observations=24)
    for i, latent in enumerate(b):
        input_state = _measure(target_world, t_ground, latent, ('target', i))
        target.observe(input_state, target_teacher(latent))
        scratch.observe(input_state, target_teacher(latent))
    source_fp = frozen.fingerprint
    derived = FrozenDerived(target)
    new_inputs = [_measure(new_world, n_ground, latent, ('eval', j))
                  for j, latent in enumerate(test_states)]
    labels = tuple(target_teacher(latent) for latent in test_states)
    transferred = _score(tuple(derived.predict(x) for x in new_inputs), labels)
    source_scores = _score(tuple(frozen.predict(x) for x in new_inputs),
                           tuple(source_teacher(x) for x in test_states))
    raw_index_features = tuple(
        _measure(new_world, s_ground, latent, ('eval', j))
        for j, latent in enumerate(test_states))
    unaligned = _score(tuple(derived.predict(x) for x in raw_index_features), labels)
    wrong_features = tuple(
        _measure(new_world, wrong_ground, latent, ('eval', j))
        for j, latent in enumerate(test_states))
    wrong_actions = _score(tuple(derived.predict(x) for x in wrong_features), labels)
    scratch_score = _score(tuple(scratch.predict(x) for x in new_inputs), labels)
    # One channel from each calibrated factor, one sensor read, no redundancy.
    fragile = tuple(_measure(new_world, n_ground, latent, ('eval', j), single_channel=True)
                    for j, latent in enumerate(test_states))
    fragile_score = _score(tuple(derived.predict(x) for x in fragile), labels)
    if source_fp != frozen.fingerprint or frozen.verify_unchanged() is not None:
        raise AssertionError('PREVIOUSLY_LEARNED_CONCEPT_MUTATED')
    restored = InterventionGrounder.from_snapshot(n_ground.snapshot())
    if any(restored.decode(new_world.measure(x, ('eval', i))) != new_inputs[i]
           for i, x in enumerate(test_states)):
        raise AssertionError('RELOADED_GROUNDER_DISAGREES')
    return {'seed': seed, 'source_status': source.define()['status'],
            'target_status': target.define()['status'],
            'metrics': {'grounded_target_transfer': transferred,
                        'grounded_source_retention': source_scores,
                        'no_target_room_alignment': unaligned,
                        'wrong_action_identity': wrong_actions,
                        'raw_scratch_from_target_labels': scratch_score,
                        'single_channel_decode': fragile_score},
            'actual_costs': {'intervention_transition_pairs': 3 * N_ACTIONS * CALIB_PAIRS_PER_ACTION + N_ACTIONS * CALIB_PAIRS_PER_ACTION,
                             'source_supervised_labels': SOURCE_ROWS,
                             'target_supervised_labels': TARGET_ROWS,
                             'new_world_supervised_labels': 0,
                             'new_world_heldout_test_cases': HOLDOUT_ROWS,
                             'sensor_readouts_per_case': READS,
                             'raw_sensor_channels': N_SENSORS},
            'grounding': {room: model.audit() for room, model in
                          [('source', s_ground), ('target', t_ground), ('new', n_ground)]},
            'source_fingerprint': source_fp,
            'target_inputs': target.define().get('inputs'),
            'seconds': round(perf_counter() - start, 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--output', type=str, required=True)
    opt = parser.parse_args()
    begun = perf_counter()
    output = {'version': VERSION, 'seeds': opt.seeds, 'results': []}
    failures = 0
    for seed in opt.seeds:
        try:
            row = run_seed(seed)
            print('SEED', seed, 'grounded transfer', row['metrics']['grounded_target_transfer'],
                  'wrong action', row['metrics']['wrong_action_identity'], flush=True)
        except Exception as error:
            # Preserve failed seeds rather than silently filtering the sample.
            row = {'seed': seed, 'status': 'RUN_FAILED', 'error_type': type(error).__name__,
                   'error': str(error)}
            failures += 1
            print('SEED_FAILED', seed, repr(error), flush=True)
        output['results'].append(row)
        Path(opt.output).write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    output['seconds'] = round(perf_counter() - begun, 3)
    output['failed_seeds'] = failures
    Path(opt.output).write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
