"""CPU-only, example-free concept-graph induction from frozen learned concepts.

Research scope: predefined Boolean features and two-input Boolean compositions.
A target is NOT told which frozen concept(s) or raw feature to use. It learns
four-cell marginal statistics for every pair of candidate primitives and
retains only bounded counts. Newly learned targets can become immutable source
nodes for further learning, without replaying their original observations.

This is not an open-world semantic understanding engine or causal reasoner.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
import json

from mentra.concept_beliefs import _check_features
from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer
from mentra.concept_reuse import FrozenSource


def _digest(state: dict) -> str:
    return sha256(json.dumps(state, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


class FrozenDerived:
    """Snapshot + fixed prediction table, independent of later learner updates.

    Reusable concepts are frozen capabilities, not copied training examples.
    The complete provenance snapshot is retained once for standalone export;
    prediction does not repeatedly deserialize all ancestral models.
    """
    def __init__(self, learned: 'ConceptGraph'):
        if not isinstance(learned, ConceptGraph) or learned.define()['status'] != 'SUPPORTED_COMPOSITE':
            raise ValueError('SOURCE_GRAPH_NOT_IDENTIFIED')
        self.name = learned.name
        self.features = learned.features
        self._snapshot = deepcopy(learned.export_state())
        self.fingerprint = _digest(self._snapshot)
        self._table = {x: learned.predict(x)
                       for x in product((False, True), repeat=len(self.features))}
        if any(type(v) is not bool for v in self._table.values()):
            raise RuntimeError('FROZEN_GRAPH_HAS_UNSUPPORTED_INPUTS')

    @classmethod
    def from_snapshot(cls, state):
        # Rebuild only once from an independently supplied trusted snapshot.
        graph = ConceptGraph.from_state(state)
        return cls(graph)

    def predict(self, x: tuple[bool, ...]) -> bool:
        _check_features(x, len(self.features))
        return self._table[x]

    def verify_unchanged(self):
        if _digest(self._snapshot) != self.fingerprint:
            raise RuntimeError('FROZEN_GRAPH_CHANGED')

    def state(self):
        self.verify_unchanged()
        return deepcopy(self._snapshot)


def _snapshot_source(src):
    if isinstance(src, FrozenSource):
        return {'kind': 'base', 'name': src.name, 'fingerprint': src.fingerprint,
                'belief': src.state()}
    if isinstance(src, FrozenDerived):
        return {'kind': 'derived', 'name': src.name, 'fingerprint': src.fingerprint,
                'belief': src.state()}
    raise TypeError('UNSUPPORTED_FROZEN_CONCEPT')


def _restore_source(row):
    if not isinstance(row, dict) or set(row) != {'kind', 'name', 'fingerprint', 'belief'}:
        raise ValueError('INVALID_SOURCE_SNAPSHOT')
    if row['kind'] == 'base':
        node = FrozenSource(EvolvingConcept.from_belief(row['belief']))
    elif row['kind'] == 'derived':
        node = FrozenDerived.from_snapshot(row['belief'])
    else:
        raise ValueError('UNKNOWN_SOURCE_SNAPSHOT_KIND')
    if node.name != row['name'] or node.fingerprint != row['fingerprint']:
        raise ValueError('TAMPERED_SOURCE_BELIEF')
    return node


class ConceptGraph:
    """Infer a two-node rule from teacher feedback without retaining examples.

    The chosen nodes may be raw Boolean properties OR frozen prior concepts,
    including a derived concept learned by a different ConceptGraph. All
    source combinations are searched, not task-specific ones selected by code.
    """
    FORMAT = 'MENTRA_STREAMED_COMPOSITE_CONCEPT_GRAPH_V1'

    def __init__(self, name: str, sources: tuple, *, min_examples: int = 24,
                 min_cell_support: int = 2):
        if type(name) is not str or not name.isidentifier():
            raise ValueError('INVALID_CONCEPT_NAME')
        if (not isinstance(sources, tuple) or not 1 <= len(sources) <= 6 or
                not all(isinstance(s, (FrozenSource, FrozenDerived)) for s in sources)):
            raise ValueError('INVALID_FROZEN_SOURCES')
        if (type(min_examples) is not int or min_examples != 24 or
                type(min_cell_support) is not int or min_cell_support != 2):
            raise ValueError('RESEARCH_CONTRACT_LOCKED')
        features = sources[0].features
        if any(s.features != features for s in sources):
            raise ValueError('FEATURE_SCHEMA_MISMATCH')
        if name in {s.name for s in sources} or len(set(s.name for s in sources)) != len(sources):
            raise ValueError('DUPLICATE_OR_RECURSIVE_CONCEPT_NAME')
        self.name = name
        self.features = features
        self.sources = tuple(sorted(sources, key=lambda s: s.name))
        self._nodes = tuple((f'feature:{i}', None, i) for i in range(len(features))) + tuple(
            (f'concept:{s.name}', s, None) for s in self.sources)
        self._candidates = {}
        for a, b in combinations(range(len(self._nodes)), 2):
            self._candidates[(a, b)] = StreamingConceptComposer(
                name, ('node_left', 'node_right'), max_arity=2,
                min_context_support=min_cell_support, min_observations=min_examples)
        self.observations = 0
        self._cached = None
        # One-time materialization of unlabeled *feature* predictions only.
        # No teacher outcomes or example rows are present in this table.
        self._universe = tuple(product((False, True), repeat=len(self.features)))
        source_tables = {s.name: tuple(s.predict(x) for x in self._universe)
                         for s in self.sources}
        if any(type(v) is not bool for table in source_tables.values() for v in table):
            raise RuntimeError('INCOMPLETE_FROZEN_SOURCE_PREDICTION')
        self._node_table = tuple(tuple(
            raw[i] if source is None else source_tables[source.name][index]
            for _, source, i in self._nodes)
            for index, raw in enumerate(self._universe))

    def _values(self, raw):
        # Avoid repetitive computation of the same frozen source posterior.
        index = 0
        for bit in raw:
            index = (index << 1) | int(bit)
        return self._node_table[index]

    def observe(self, raw: tuple[bool, ...], outcome: bool):
        _check_features(raw, len(self.features))
        if type(outcome) is not bool:
            raise TypeError('BOOLEAN_TEACHER_FEEDBACK_REQUIRED')
        for s in self.sources: s.verify_unchanged()
        values = self._values(raw)
        for (i, j), learner in self._candidates.items():
            learner.observe((values[i], values[j]), outcome)
        self.observations += 1
        self._cached = None

    def _choose(self):
        # This learner's own observations are the only permitted updates;
        # source state is frozen. A cache hit avoids hashing a nested DAG for
        # every held-out input. observe() and export_state() verify all sources.
        if self._cached is not None:
            return self._cached
        for s in self.sources: s.verify_unchanged()
        valid = [(a, b, engine.candidate()) for (a, b), engine in self._candidates.items()]
        valid = [item for item in valid if item[2] is not None]
        if not valid:
            self._cached = (None, 'NO_SUPPORTED_TWO_NODE_RELATION')
            return self._cached
        # Only unlabeled feature combinations; never test answers.
        all_values = self._node_table
        identical = None
        for a, b, rule in valid:
            signature = tuple(rule.predict((vals[a], vals[b])) for vals in all_values)
            if identical is None:
                identical = signature
            elif signature != identical:
                self._cached = (None, 'AMBIGUOUS_COMPOSITE_EXPLANATIONS')
                return self._cached
        chosen = min(valid, key=lambda it: (
            len(it[2].clauses), len(it[2].subset), self._nodes[it[0]][0], self._nodes[it[1]][0]))
        self._cached = (chosen, 'SUPPORTED_COMPOSITE')
        return self._cached

    def predict(self, raw: tuple[bool, ...]):
        _check_features(raw, len(self.features))
        selected, _ = self._choose()
        if selected is None:
            return None
        i, j, rule = selected
        vals = self._values(raw)
        return rule.predict((vals[i], vals[j]))

    def define(self):
        selected, status = self._choose()
        result = {'status': status, 'observations': self.observations,
                  'provisional': True, 'stored_example_rows': 0}
        if selected is not None:
            i, j, rule = selected
            result.update({'inputs': [self._nodes[i][0], self._nodes[j][0]],
                           'expression': rule.structure(),
                           'source_fingerprints': {s.name: s.fingerprint for s in self.sources}})
        return result

    def summary(self):
        return {'status': self.define()['status'],
                'observations': self.observations,
                'candidate_pairs': len(self._candidates),
                'scalar_count_slots': sum(v.scalar_count_slots for v in self._candidates.values()),
                'stored_example_rows': 0,
                'source_names': [s.name for s in self.sources]}

    def export_state(self):
        for s in self.sources: s.verify_unchanged()
        return {'format': self.FORMAT, 'name': self.name,
                'sources': [_snapshot_source(s) for s in self.sources],
                'observations': self.observations,
                'candidate_states': [self._candidates[key].export_belief()
                                     for key in sorted(self._candidates)]}

    @classmethod
    def from_state(cls, row):
        if not isinstance(row, dict) or set(row) != {'format','name','sources','observations','candidate_states'} or row['format'] != cls.FORMAT:
            raise ValueError('INVALID_GRAPH_STATE')
        if not isinstance(row['sources'], list) or not isinstance(row['candidate_states'], list):
            raise ValueError('INVALID_GRAPH_STATE_TYPE')
        sources = tuple(_restore_source(s) for s in row['sources'])
        obj = cls(row['name'], sources)
        n = row['observations']
        if type(n) is not int or n < 0 or len(row['candidate_states']) != len(obj._candidates):
            raise ValueError('CORRUPT_GRAPH_COUNTS')
        for k, state in zip(sorted(obj._candidates), row['candidate_states']):
            restored = StreamingConceptComposer.from_belief(state)
            template = obj._candidates[k]
            if (restored.observations != n or restored.feature_names != template.feature_names
                    or restored.max_arity != 2 or restored.name != template.name
                    or restored.corrections != 0 or restored._revision_requires_recheck):
                raise ValueError('CORRUPT_GRAPH_CANDIDATE')
            obj._candidates[k] = restored
        obj.observations = n
        return obj

    def correct(self, *_args, **_kwargs):
        raise RuntimeError('CORRECTION_REQUIRES_VERIFIED_EXTERNAL_EVENT_PROVENANCE')
