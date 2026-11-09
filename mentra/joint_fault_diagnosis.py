"""Mentra research: isolate sensor rewiring, uncertain feedback, and concept drift.

An explicitly BOUNDED Boolean experiment. Stable intervention IDs and a limited
rule grammar are still required; neither latent physical identities nor target
teacher formulas are imported by this module. It never stores raw examples.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from mentra.concept_revision import ConceptRevision, SafeConceptRegistry
from mentra.intervention_grounding import InterventionGrounder

VOTES_PER_QUESTION = 9
MIN_VOTES_TO_ACCEPT = 6


def _digest(body):
    return sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class VoteDecision:
    value: bool | None
    yes: int
    no: int
    dissent: int


def reliable_vote(votes: tuple[bool, ...]) -> VoteDecision:
    """Explicit 9-response majority with 6/9 quorum; uncertainty abstains.

    Votes are assumed independent enough for repetition to help. Correlated
    dishonest supervision is not solved by a majority; see negative control.
    """
    if (type(votes) is not tuple or len(votes) != VOTES_PER_QUESTION or
            any(type(x) is not bool for x in votes)):
        raise ValueError('NINE_BINARY_TEACHER_RESPONSES_REQUIRED')
    yes=sum(votes)
    no=len(votes)-yes
    value = True if yes>=MIN_VOTES_TO_ACCEPT else False if no>=MIN_VOTES_TO_ACCEPT else None
    return VoteDecision(value, yes, no, min(yes,no))


class JointFaultDiagnosis:
    """Guarded concept update with separate sensor and label fault evidence.

    The caller supplies measured sensor frames and repeated teacher responses;
    this learner never sees hidden latent states or teacher outcome formulas.
    Source models and descendants retain immutable fingerprints and can only be
    exposed through SafeConceptRegistry after appropriate validation.
    """
    def __init__(self, frozen_reference_grounder: InterventionGrounder,
                 sources: tuple, stale_concept, descendants: tuple,
                 dependencies: dict, query_pool: tuple, audit_pool: tuple):
        if not isinstance(frozen_reference_grounder,InterventionGrounder) or frozen_reference_grounder.audit()['status']!='GROUNDED':
            raise ValueError('CALIBRATED_REFERENCE_REQUIRED')
        self._reference_digest=_digest(frozen_reference_grounder.snapshot())
        self._reference_anchors=frozen_reference_grounder.snapshot()['anchors']
        self._reference=frozen_reference_grounder
        self._grounder=InterventionGrounder()
        self.revision=ConceptRevision(sources,stale_concept,tuple(x.name for x in descendants),query_pool,audit_pool)
        self.registry=SafeConceptRegistry(self.revision,descendants,dependencies)
        self._grounded=False
        self._fault=None
        self._mapping_changed=False
        self._noise_disagreements=0
        self._teacher_responses=0
        self._questions=0
        self._physical_readings=0
        self._probe_action_activations=0
        self._journal=sha256(b'MENTRA_JOINT_FAULT_V1')

    def _check_reference(self):
        if _digest(self._reference.snapshot()) != self._reference_digest:
            self._fault='REFERENCE_GROUNDING_CHANGED'
            raise RuntimeError(self._fault)

    def observe_calibration(self, action:int, before:tuple[bool,...], after:tuple[bool,...]):
        self._check_reference()
        if self._grounded or self._fault:raise RuntimeError('CALIBRATION_CLOSED_OR_FAULTED')
        self._grounder.observe_transition(action,before,after)

    def finish_calibration(self):
        self._check_reference()
        if self._grounded or self._fault:raise RuntimeError('CALIBRATION_CLOSED_OR_FAULTED')
        try:self._grounder.finish()
        except (ValueError,RuntimeError):
            self._fault='SENSOR_GROUNDING_UNRESOLVED'
            return False
        self._grounded=True
        self._mapping_changed=self._grounder.snapshot()['anchors']!=self._reference_anchors
        return True

    def _check_frames(self, expected:tuple[bool,...], frames:tuple[tuple[bool,...],...]):
        self._check_reference()
        if not self._grounded or self._fault:raise RuntimeError('SENSOR_REPAIR_NOT_VALIDATED')
        if type(expected) is not tuple or len(expected)!=8 or any(type(x) is not bool for x in expected):
            raise ValueError('INVALID_REQUESTED_INTERVENTION_STATE')
        actual=self._grounder.decode(frames)
        self._physical_readings+=len(frames)
        self._probe_action_activations+=sum(expected)
        if actual!=expected:
            self._fault='SENSOR_DECODING_CONTRADICTS_REQUESTED_ACTION'
            return False
        return True

    def _vote(self, votes:tuple[bool,...]):
        self._teacher_responses+=VOTES_PER_QUESTION
        result=reliable_vote(votes)
        self._noise_disagreements+=result.dissent
        self._questions+=1
        self._journal.update(f'{result.yes},{result.no};'.encode())
        if result.value is None:
            self._fault='TEACHER_EVIDENCE_AMBIGUOUS'
        return result.value

    def verify_sources(self, anchors:tuple, frames:tuple, vote_pairs:tuple):
        """Check parent/sibling *before* using them for target repair.

        Each of eight states has two independent 9-vote teacher questions.
        """
        self._check_reference()
        if self._fault or not self._grounded:raise RuntimeError('GROUNDING_REQUIRED')
        if len(anchors)!=8 or len(frames)!=8 or len(vote_pairs)!=8:
            raise ValueError('EIGHT_ANCHORS_REQUIRED')
        labels=[]
        for state,observation,pair in zip(anchors,frames,vote_pairs):
            if not self._check_frames(state,observation):return False
            if type(pair) is not tuple or len(pair)!=2:raise ValueError('DUAL_SOURCE_LABELS_REQUIRED')
            votes=tuple(self._vote(v) for v in pair)
            if self._fault:return False
            labels.append(votes)
        valid=self.revision.verify_anchors(tuple(labels), anchors)
        if not valid:self._fault='PRIOR_CONCEPT_INCONSISTENT'
        return valid

    def next_question(self):
        self._check_reference()
        if self._fault or not self._grounded:return None
        return self.revision.question()

    def observe_target(self,question,frames,votes):
        if question is None or question!=self.next_question():
            raise ValueError('UNSCHEDULED_TARGET_QUESTION')
        if not self._check_frames(question.state,frames):return False
        answer=self._vote(votes)
        if self._fault:return False
        self.revision.observe(question,answer)
        if self.revision.report()['status']=='OUTSIDE_REPRESENTABLE_RELATIONSHIP':
            self._fault='NO_COMPATIBLE_CONCEPT_MODEL'
        return not self._fault

    def audit_target(self,state,frames,votes):
        if self._fault:return False
        if not self._check_frames(state,frames):return False
        answer=self._vote(votes)
        if self._fault:return False
        self.revision.audit(state,answer)
        if self.revision.report()['status']=='NEW_RULE_FAILED_INDEPENDENT_AUDIT':
            self._fault='REVISED_CONCEPT_FAILED_AUDIT'
        return not self._fault

    def status(self):
        if self._fault:return self._fault
        if not self._grounded:return 'NEEDS_SENSOR_GROUNDING'
        if self.revision.accepted:
            return 'SENSORS_AND_CONCEPT_UPDATED' if self._mapping_changed else 'CONCEPT_UPDATED'
        if self.revision.revalidated_old:
            if self._noise_disagreements>0:
                return 'SENSORS_UPDATED_AND_NOISY_FEEDBACK' if self._mapping_changed else 'NOISY_FEEDBACK_ONLY'
            return 'SENSORS_UPDATED_CONCEPT_RETAINED' if self._mapping_changed else 'CONCEPT_RETAINED'
        return 'NEEDS_CONCEPT_EVIDENCE'

    def predict(self,name,frames):
        if self._fault or not self._grounded:return None
        return self.registry.predict(name,self._grounder.decode(frames))

    def report(self):
        return {'status':self.status(), 'sensor_mapping_changed':self._mapping_changed,
                'teacher_responses':self._teacher_responses,
                'teacher_questions':self._questions,
                'contradictory_teacher_votes':self._noise_disagreements,
                'physical_sensor_frames_read':self._physical_readings,
                'physical_probe_action_activations':self._probe_action_activations,
                'calibration_transition_pairs':sum(self._grounder.counts),
                'target_learner':self.revision.report(),
                'knowledge_status':self.registry.report()['nodes'] if self.revision._anchors_valid else None,
                'vote_transcript_sha256':self._journal.hexdigest(),
                'stored_raw_examples':0,
                'prior_snapshots_modified':False,
                'correlated_teacher_poisoning_ruled_out':False,
                'stable_intervention_id_assumption':True}
