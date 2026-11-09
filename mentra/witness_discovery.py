"""Research: discover verified witness *instruments* from controlled interventions.

The caller provides anonymous candidate sensors, untrusted upstream claims, and
controlled output-clamp interventions with known *imposed* state. This does NOT
infer truth without a reference. The reference is an explicit assumption.
No previously certified witness identities or teacher target labels are input.

An instrument is usable only if: its action changes the connection between
outcome and measured bit, both reference contexts agree for every cell, its
upstream provenance is disjoint from the output group, and another distinct
physical root can provide a second mechanism. Calibration contexts cannot
prove invariance in arbitrary unseen settings; provenance may be dishonest.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from itertools import combinations
from mentra.causal_evidence import READS, _strict_bits
from mentra.causal_triangulation import WitnessCalibration, LearnedWitness, CausalTriangulator
from mentra.evidence_provenance import ProvenanceGraph


@dataclass(frozen=True)
class CandidateInstrument:
    identifier: str
    action_cost: int

    def __post_init__(self):
        if type(self.identifier) is not str or not self.identifier.isidentifier():
            raise ValueError('INVALID_CANDIDATE_ID')
        if type(self.action_cost) is not int or self.action_cost < 1:
            raise ValueError('INVALID_CANDIDATE_ACTION_COST')


class WitnessDiscoverer:
    """Finite eight-cell controlled trial of anonymous candidate instruments.

    Data fed in each step is a repeated sensor bit batch. Only decoded cell
    values + one digest per observation are stored, not raw bit arrays.
    A candidate's evidence is sealed once all 8 cells are observed.
    """
    def __init__(self, provenance: ProvenanceGraph, outcome_devices: tuple[str, str],
                 candidates: tuple[CandidateInstrument, ...]):
        if type(provenance) is not ProvenanceGraph:
            raise ValueError('PROVENANCE_REQUIRED')
        if type(outcome_devices) is not tuple or len(outcome_devices)!=2 or (
            any(type(s) is not str for s in outcome_devices) or outcome_devices[0]==outcome_devices[1]):
            raise ValueError('INVALID_OUTCOME_DEVICES')
        roots1,roots2=(provenance.roots(s) for s in outcome_devices)
        if not roots1 & roots2:
            raise ValueError('OUTPUT_ROOT_GROUP_NOT_DECLARED')
        if type(candidates) is not tuple or len(candidates)<2 or len(candidates)>32 or (
            any(type(s) is not CandidateInstrument for s in candidates)):
            raise ValueError('INVALID_CANDIDATE_PORTFOLIO')
        names=[c.identifier for c in candidates]
        if len(set(names))!=len(names) or any(s in outcome_devices for s in names):
            raise ValueError('DUPLICATE_CANDIDATE')
        for s in names:provenance.roots(s)
        self._provenance=provenance
        self._outcome_roots=roots1|roots2
        self._outcome_devices=outcome_devices
        self._candidates={c.identifier:c for c in candidates}
        self._evidence={s:{} for s in names}
        self._digests={s:sha256(b'WITNESS_DISCOVERY_V1') for s in names}
        self._sealed=False
        self._rejected={}
        self._chosen=None
        self.raw_bits_seen=0
        self.calibration_action_activations=0

    @staticmethod
    def cells():
        return tuple((y,act,context) for y in (False,True)
                     for act in (False,True) for context in (0,1))

    def observe(self, instrument: str, imposed_outcome: bool, action: bool,
                context: int, raw_sensor_bits: tuple[bool, ...]):
        if self._sealed:raise ValueError('CALIBRATION_ALREADY_SEALED')
        if instrument not in self._candidates:raise ValueError('UNKNOWN_INSTRUMENT')
        if type(imposed_outcome) is not bool or type(action) is not bool or (
            type(context) is not int or context not in (0,1)):
            raise ValueError('INVALID_CONTROLLED_INTERVENTION')
        if type(raw_sensor_bits) is not tuple or len(raw_sensor_bits)!=READS or (
            any(type(x) is not bool for x in raw_sensor_bits)):
            raise ValueError('INVALID_SENSOR_BATCH')
        key=(imposed_outcome,action,context)
        if key in self._evidence[instrument]:raise ValueError('DUPLICATE_CALIBRATION_CELL')
        value=_strict_bits(raw_sensor_bits)
        self._evidence[instrument][key]=value
        self._digests[instrument].update(f'{int(imposed_outcome)}{int(action)}{context}:{value};'.encode())
        self.raw_bits_seen+=READS
        self.calibration_action_activations+=int(action)

    def select(self):
        if self._sealed:raise ValueError('DISCOVERY_ALREADY_COMPLETED')
        self._sealed=True
        complete=set(self.cells())
        eligible=[]
        for name,c in sorted(self._candidates.items()):
            d=self._evidence[name]
            if set(d)!=complete:
                self._rejected[name]='INCOMPLETE_CONTROLLED_INTERVENTIONS';continue
            if any(v is None for v in d.values()):
                self._rejected[name]='AMBIGUOUS_CALIBRATION';continue
            if any(d[(y,a,0)]!=d[(y,a,1)] for y in (False,True) for a in (False,True)):
                self._rejected[name]='NUISANCE_CONTEXT_DEPENDENCE';continue
            if d[(False,False,0)]!=d[(True,False,0)]:
                self._rejected[name]='PASSIVE_CORRELATION_NOT_INTERVENTIONAL';continue
            if d[(False,True,0)]==d[(True,True,0)]:
                self._rejected[name]='NO_OUTCOME_DISCRIMINATION';continue
            roots=self._provenance.roots(name)
            if roots & self._outcome_roots:
                self._rejected[name]='DEPENDENT_ON_OUTCOME_DEVICE';continue
            cells=tuple(WitnessCalibration(y,a,
                tuple(d[(y,a,0)] for _ in range(READS)),
                tuple(d[(y,a,1)] for _ in range(READS)))
                for y in (False,True) for a in (False,True))
            witness=LearnedWitness(name,cells,(0,c.action_cost))
            eligible.append((c.action_cost,name,roots,witness))
        # Lowest action cost among pairs with genuinely distinct declared roots.
        pairs=[(a[0]+b[0],tuple(sorted((a[1],b[1]))),a,b)
               for a,b in combinations(eligible,2) if not a[2]&b[2]]
        if not pairs:
            self._chosen=None
            return None
        _,_,left,right=min(pairs,key=lambda z:(z[0],z[1]))
        self._chosen=(left[3],right[3])
        return self._chosen

    def triangulator(self,old_signature: tuple[bool,...]|None=None):
        if not self._sealed:raise ValueError('DISCOVERY_NOT_SEALED')
        if self._chosen is None:return None
        return CausalTriangulator(self._provenance,self._outcome_devices,*self._chosen,
                                  old_signature=old_signature)

    def report(self):
        return {'status':'SELECTED' if self._chosen is not None else
                  ('NO_SUPPORTED_PAIR' if self._sealed else 'COLLECTING'),
                'selected_names':[] if self._chosen is None else [w.name for w in self._chosen],
                'rejected':dict(self._rejected),
                'candidates':len(self._candidates),
                'calibration_sensor_bits':self.raw_bits_seen,
                'calibration_action_activations':self.calibration_action_activations,
                'reference_clamp_distinct_assignments':2,
                'reference_clamp_trials':sum(map(len,self._evidence.values())),
                'calibration_trace_sha256':sha256(json.dumps(
                    {k:self._digests[k].hexdigest() for k in sorted(self._digests)},
                    sort_keys=True).encode()).hexdigest(),
                'raw_examples_saved':0,
                'declared_roots_authenticated':False,
                'reference_intervention_infallible':False,
                'assumed_max_faulty_root_groups':1}
