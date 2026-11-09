"""Conservative functional repair when physical timing no longer anchors meaning.

A trusted teacher can answer a small number of *concept* questions about
isolated local interventions. Compare those responses to predictions from
previously learned, frozen concepts; infer every compatible action mapping,
not a guessed single identity. Predict only when EVERY compatible mapping
agrees. Otherwise abstain. This is task-conditional semantic equivalence,
not recovery of unique physical identity or independent language meaning.

Known assumptions: exactly eight binary interventions; an isolated operation
starts from a controlled all-off baseline; trusted probe labels; sources are
frozen and correct within the represented domain. No raw observation rows are
persisted and no source model is updated.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class SemanticAnchorVerdict:
    status: str
    compatible_mappings: int
    reason: str


class FunctionalAnchorRepair:
    MAX_MAPPINGS = 2048
    ACTIONS = 8

    def __init__(self, concepts: tuple):
        if not isinstance(concepts, tuple) or not 1 <= len(concepts) <= 4:
            raise ValueError('FROZEN_CONCEPTS_REQUIRED')
        if any(not hasattr(c, 'predict') or not hasattr(c, 'fingerprint') or
               len(c.features) != self.ACTIONS for c in concepts):
            raise ValueError('INCOMPATIBLE_CONCEPT_REPRESENTATIONS')
        self._concepts = concepts
        self._source_fingerprints = tuple(c.fingerprint for c in concepts)
        self._mappings: tuple[tuple[int, ...], ...] = ()
        self._tables: tuple[tuple[bool, ...], ...] = ()
        self._last = SemanticAnchorVerdict('UNVERIFIED', 0, 'NO_TRUSTED_PROBES')

    def _verify_source(self):
        if any(c.fingerprint != fp for c,fp in zip(self._concepts, self._source_fingerprints)):
            raise RuntimeError('SOURCE_IDENTITY_CHANGED')
        for c in self._concepts:
            c.verify_unchanged()

    def calibrate(self, isolated_probes: tuple[tuple[bool, ...], ...]):
        """One row per observed action, one trusted output per frozen concept.

        Rows must come from fresh local single-action interventions. This API
        receives ONLY action positions and labels: never hidden physical IDs.
        All compatible permutations are retained. Exceeding the finite cap
        returns UNDERIDENTIFIED rather than arbitrarily choosing a mapping.
        """
        self._verify_source()
        self._mappings=()
        self._tables=()
        if (not isinstance(isolated_probes, tuple) or len(isolated_probes) != self.ACTIONS or
                any(not isinstance(row, tuple) or len(row) != len(self._concepts) or
                    any(type(y) is not bool for y in row) for row in isolated_probes)):
            raise ValueError('EIGHT_ISOLATED_PROBES_PER_CONCEPT_REQUIRED')
        # Precompute tiny, fixed-domain *predictions*, not a library of labeled
        # training rows. This prevents re-evaluating nested frozen concepts once
        # per possible mapping, while preserving explicit source verification.
        domain=tuple(tuple(bool(mask & (1 << (7-i))) for i in range(8))
                     for mask in range(256))
        tables=tuple(tuple(concept.predict(x) for x in domain)
                     for concept in self._concepts)
        if any(type(v) is not bool for table in tables for v in table):
            self._last=SemanticAnchorVerdict('UNSUPPORTED',0,'FROZEN_CONCEPT_CANNOT_PREDICT_PROBE')
            return self._last
        reference_signatures=[]
        for canonical in range(self.ACTIONS):
            x=tuple(k==canonical for k in range(self.ACTIONS))
            index=sum(int(bit) << (7-i) for i,bit in enumerate(x))
            reference_signatures.append(tuple(table[index] for table in tables))
        candidates=[tuple(j for j,signature in enumerate(reference_signatures) if signature==obs)
                    for obs in isolated_probes]
        if any(not opts for opts in candidates):
            self._last=SemanticAnchorVerdict('CONTRADICTION',0,'PROBE_RESPONSE_NOT_EXPLAINED_BY_PRIORS')
            return self._last
        solutions=[]
        def assign(index,used,mapping):
            if len(solutions)>self.MAX_MAPPINGS:return
            if index==self.ACTIONS:
                solutions.append(tuple(mapping));return
            for canonical in candidates[index]:
                if canonical not in used:
                    assign(index+1,used|{canonical},mapping+[canonical])
        assign(0,set(),[])
        if not solutions:
            self._last=SemanticAnchorVerdict('CONTRADICTION',0,'NO_BIJECTIVE_CONCEPT_MAPPING')
        elif len(solutions)>self.MAX_MAPPINGS:
            self._last=SemanticAnchorVerdict('UNDERIDENTIFIED',len(solutions),
                                            'TOO_MANY_EQUIVALENT_ACTION_IDENTITIES')
        else:
            self._mappings=tuple(solutions)
            self._tables=tables
            self._last=SemanticAnchorVerdict('VERIFIED_FOR_FROZEN_CONCEPTS',len(solutions),
                                            'FUNCTIONAL_EQUIVALENCE_NOT_PHYSICAL_IDENTITY')
        return self._last

    def predict(self, observed_features: tuple[bool, ...], concept_index: int):
        self._verify_source()
        if (not isinstance(observed_features, tuple) or len(observed_features)!=self.ACTIONS or
                any(type(x) is not bool for x in observed_features)):
            raise ValueError('INVALID_NEW_ROOM_FEATURES')
        if type(concept_index) is not int or not 0 <= concept_index < len(self._concepts):
            raise ValueError('UNKNOWN_FROZEN_CONCEPT')
        if not self._mappings:
            return None
        output=None
        table=self._tables[concept_index]
        for mapping in self._mappings:
            # observed index -> canonical index, without selecting one as truth
            index=0
            for action,k in enumerate(mapping):
                if observed_features[action]:index|=1 << (7-k)
            value=table[index]
            if output is None:output=value
            elif output!=value:return None
        return output

    def audit(self) -> dict:
        self._verify_source()
        return {'status':self._last.status,'reason':self._last.reason,
                'possible_action_permutations':self._last.compatible_mappings,
                'trusted_probe_labels':self.ACTIONS*len(self._concepts) if self._last.status!='UNVERIFIED' else 0,
                'source_concepts_modified':False,'raw_example_rows_saved':0,
                'scope':'CONSENSUS_FOR_THIS_FROZEN_CONCEPT_PORTFOLIO_ONLY'}
