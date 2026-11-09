"""Research: active causal triangulation across three declared trust-root groups.

Two outcome sensors sharing infrastructure count as ONE empirical witness. Two
separately calibrated downstream *mechanisms*, activated by different actions,
provide the other groups. When the first downstream witness disagrees with the
outcome group, query the second. Two agreeing independent groups decide.

Assumptions, not proven facts: verified calibration labels, honest declared
ancestry and at most ONE faulty root group. The algorithm cannot detect a
coordinated compromise of two groups or a concealed shared dependency.

No example history: a four-cell target rule, its independent nuisance audit,
and constant-size counters are retained. This is not general causal semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from mentra.causal_evidence import PAIRS, READS, _strict_bits
from mentra.evidence_provenance import ProvenanceGraph


def _bits(x):
    d = _strict_bits(x)
    return d


@dataclass(frozen=True)
class WitnessCalibration:
    outcome: bool
    action: bool
    first_context: tuple[bool, ...]
    second_context: tuple[bool, ...]


class LearnedWitness:
    """Infer physical consequence from 8 trusted calibration observations.

    Two nuisance contexts per (output, intervention) cell. Only the training
    phase receives known *outcome* labels; the target evaluation does not.
    """
    def __init__(self, name: str, calibration: tuple[WitnessCalibration, ...],
                 action_costs: tuple[int, int]):
        if type(name) is not str or not name.isidentifier():
            raise ValueError('INVALID_WITNESS_NAME')
        if (type(action_costs) is not tuple or len(action_costs)!=2 or
                any(type(x) is not int or x<0 for x in action_costs)):
            raise ValueError('INVALID_INTERVENTION_COST')
        if (type(calibration) is not tuple or len(calibration)!=4 or
                any(type(r) is not WitnessCalibration for r in calibration)):
            raise ValueError('FOUR_TWICE_REPLICATED_CALIBRATION_CELLS_REQUIRED')
        truth={}; count={}
        for row in calibration:
            if type(row.outcome) is not bool or type(row.action) is not bool:
                raise ValueError('INVALID_CALIBRATION_LABEL')
            key=(row.outcome,row.action)
            if key in truth:
                raise ValueError('DUPLICATE_CALIBRATION_CELL')
            a,b=_bits(row.first_context),_bits(row.second_context)
            if a is None or b is None or a!=b:
                raise ValueError('INCONSISTENT_WITNESS_CALIBRATION')
            truth[key]=a;count[key]=2*READS
        if len(truth)!=4:
            raise ValueError('MISSING_WITNESS_CALIBRATION_CELL')
        discriminators=[(action_costs[int(act)],int(act),act)
                        for act in (False,True) if truth[(False,act)] != truth[(True,act)]]
        if not discriminators:
            raise ValueError('NO_CAUSALLY_INFORMATIVE_INTERVENTION')
        self.name=name
        self._table=truth
        self.action=min(discriminators)[2]
        self.action_cost=action_costs[int(self.action)]
        self.calibration_labels=8  # trusted outcome states, not test labels
        self.calibration_sensor_bits=sum(count.values())
        self.fingerprint=sha256(json.dumps({'name':name,'table':sorted(
            (int(y),int(a),int(v)) for (y,a),v in truth.items()),
            'action':int(self.action),'costs':action_costs},sort_keys=True).encode()).hexdigest()

    def infer(self, witness_bit: bool):
        if type(witness_bit) is not bool:
            raise ValueError('INVALID_WITNESS_VALUE')
        return witness_bit==self._table[(True,self.action)]

    def expected(self,outcome:bool,action:bool):
        if type(outcome) is not bool or type(action) is not bool:
            raise ValueError('INVALID_WITNESS_INPUT')
        return self._table[(outcome,action)]


class CausalTriangulator:
    """Bounded, two-phase physical verification of a four-cell concept.

    Groups: one pair of mutually dependent outcome sensors; two independent
    consequence mechanisms. A 2-of-3 distinct-root agreement is required.
    An independent *audit context* for each cell must repeat the rule.
    """
    def __init__(self, provenance:ProvenanceGraph, source_sensors:tuple[str,str],
                 first_witness:LearnedWitness, second_witness:LearnedWitness,
                 *, old_signature:tuple[bool,...]|None=None):
        if type(provenance) is not ProvenanceGraph:
            raise ValueError('INVALID_PROVENANCE')
        if (type(source_sensors) is not tuple or len(source_sensors)!=2 or
                any(type(x) is not str or not x for x in source_sensors) or
                source_sensors[0]==source_sensors[1]):
            raise ValueError('TWO_DISTINCT_OUTCOME_SENSORS_REQUIRED')
        if (type(first_witness) is not LearnedWitness or
                type(second_witness) is not LearnedWitness or
                first_witness.name == second_witness.name):
            raise ValueError('TWO_DISTINCT_CALIBRATED_WITNESSES_REQUIRED')
        if old_signature is not None and (type(old_signature) is not tuple or
                len(old_signature)!=4 or any(type(x) is not bool for x in old_signature)):
            raise ValueError('INVALID_OLD_SIGNATURE')
        a,b=(provenance.roots(s) for s in source_sensors)
        w1=provenance.roots(first_witness.name)
        w2=provenance.roots(second_witness.name)
        self._fault=None
        if not a.intersection(b):
            self._fault='OUTCOME_ROOT_GROUP_NOT_ESTABLISHED'
        if ((a|b)&w1 or (a|b)&w2 or w1&w2):
            self._fault='THREE_INDEPENDENT_ROOT_GROUPS_NOT_ESTABLISHED'
        self._fingerprint=provenance.fingerprint
        self._sources=source_sensors
        self._w1=first_witness;self._w2=second_witness
        self._old=old_signature
        self._probe={};self._audit={}
        self._pending=None
        self._journal=sha256(b'MENTRA_CAUSAL_TRIANGULATION_V1')
        self._read_bits=0
        self._primary_actions=0
        self._secondary_actions=0
        self._source_disagreements=0
        self._primary_disagreements=0
        self._secondary_disagreements=0
        self._cost=0
        self._physical_group_roots=(sorted(a|b),sorted(w1),sorted(w2))

    @property
    def status(self):
        if self._fault:return self._fault
        if self._pending is not None:return 'SECOND_WITNESS_REQUIRED'
        if len(self._probe)<4:return 'NEEDS_CAUSAL_PROBES'
        if len(self._audit)<4:return 'NEEDS_INDEPENDENT_AUDITS'
        return 'TRIANGULATED_UNDER_ONE_FAULTY_ROOT_ASSUMPTION'

    def next_query(self):
        if self._fault or self._pending is not None:return None
        if len(self._probe)<4:
            pair=next(p for p in PAIRS if p not in self._probe)
            return ('probe',pair,self._w1.action)
        if len(self._audit)<4:
            pair=next(p for p in PAIRS if p not in self._audit)
            return ('audit',pair,self._w1.action)
        return None

    def _quarantine(self,reason):
        self._fault=reason
        self._pending=None
        return False

    def _store(self,phase,pair,value):
        if phase=='audit':
            if self._probe[pair]!=value:
                return self._quarantine('CONTEXT_DRIFT_OR_EVIDENCE_CONFLICT')
            self._audit[pair]=value
        else:
            self._probe[pair]=value
        self._journal.update(f'{phase}:{int(pair[0])}{int(pair[1])}:{int(value)};'.encode())
        return True

    def begin(self,pair,source_A,source_B,first_witness):
        next_query=self.next_query()
        if next_query is None or pair!=next_query[1]:
            raise ValueError('UNSCHEDULED_PROBE')
        phase=next_query[0]
        # Validate all binary batches before modifying state.
        a,b,w=(_bits(x) for x in (source_A,source_B,first_witness))
        self._read_bits+=3*READS
        self._primary_actions+=1
        self._cost+=self._w1.action_cost
        if a is None or b is None or w is None:
            return self._quarantine('AMBIGUOUS_RAW_MEASUREMENT')
        if a!=b:
            self._source_disagreements+=1
            return self._quarantine('DEPENDENT_OUTPUT_DEVICES_DISAGREE')
        inferred=self._w1.infer(w)
        if inferred==a:
            return self._store(phase,pair,a)
        self._primary_disagreements+=1
        self._pending=(phase,pair,a,inferred)
        return None  # caller must request independently rooted second mechanism

    def pending_intervention(self):
        if self._pending is None:return None
        return (self._pending[1],self._w2.action)

    def resolve(self,pair,second_witness):
        if self._fault or self._pending is None or pair!=self._pending[1]:
            raise ValueError('SECOND_WITNESS_NOT_REQUESTED')
        vote=_bits(second_witness)
        self._read_bits+=READS
        self._secondary_actions+=1
        self._cost+=self._w2.action_cost
        if vote is None:return self._quarantine('AMBIGUOUS_SECOND_WITNESS')
        phase,_,old,first=self._pending
        self._pending=None
        inferred=self._w2.infer(vote)
        if inferred!=old:
            self._secondary_disagreements+=1
        # With two opposite first votes, second vote resolves 2-of-3.
        return self._store(phase,pair,inferred)

    def predict(self,pair):
        if (type(pair) is not tuple or len(pair)!=2 or
                any(type(x) is not bool for x in pair)):
            raise ValueError('INVALID_INPUT_PAIR')
        if self.status!='TRIANGULATED_UNDER_ONE_FAULTY_ROOT_ASSUMPTION':return None
        return self._probe[pair]

    def report(self):
        return {'status':self.status,'raw_examples_saved':0,
                'rule_parameters':4,'probe_cells':len(self._probe),
                'audit_cells':len(self._audit),
                'source_device_disagreements':self._source_disagreements,
                'primary_witness_disagreements':self._primary_disagreements,
                'secondary_witness_disagreements':self._secondary_disagreements,
                'primary_actions':self._primary_actions,
                'secondary_actions':self._secondary_actions,
                'physical_action_cost_units':self._cost,
                'physical_sensor_bits':self._read_bits,
                'trusted_calibration_labels':self._w1.calibration_labels+self._w2.calibration_labels,
                'trusted_calibration_bits':self._w1.calibration_sensor_bits+self._w2.calibration_sensor_bits,
                'witness_fingerprints':[self._w1.fingerprint,self._w2.fingerprint],
                'declared_provenance_hash':self._fingerprint,
                'root_groups':self._physical_group_roots,
                'old_signature_retained':tuple(self._probe[p] for p in PAIRS)==self._old if len(self._probe)==4 else None,
                'trace_sha256':self._journal.hexdigest(),
                'max_faulty_root_groups_assumed':1,
                'root_independence_authenticated':False,
                'coordinated_multi_root_compromise_excluded':False}
