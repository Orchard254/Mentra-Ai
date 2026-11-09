"""Separate V2 exploratory extension: request evidence only for unresolved votes.

Does not modify the historical joint_fault_diagnosis V1 code or outcomes.
A retry is authorized only after a 9-response 5:4 / 4:5 conflict; the teacher
supplies *additional independent measurements*, not a fabricated consensus.
"""
from __future__ import annotations
from dataclasses import dataclass

from mentra.joint_fault_diagnosis import (
    JointFaultDiagnosis, MIN_VOTES_TO_ACCEPT, VOTES_PER_QUESTION, reliable_vote
)

SECOND_ROUND_THRESHOLD=11


@dataclass(frozen=True)
class VoteEvidence:
    first: tuple[bool,...]
    additional: tuple[bool,...]|None = None


class AdaptiveEvidenceDiagnosis(JointFaultDiagnosis):
    """One constrained retry, no unlimited querying, no covert tuning."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._retried_questions=0
        self._still_ambiguous_after_retry=0

    def _vote(self,evidence):
        if type(evidence) is tuple:
            evidence=VoteEvidence(evidence)
        if type(evidence) is not VoteEvidence:
            raise ValueError('STRUCTURED_VOTE_EVIDENCE_REQUIRED')
        first=reliable_vote(evidence.first)
        if first.value is not None:
            if evidence.additional is not None:
                raise ValueError('UNNECESSARY_OR_UNSCHEDULED_SECOND_ROUND')
            yes,no=first.yes,first.no
            value=first.value
            repeats=0
        else:
            if evidence.additional is None:
                raise ValueError('SECOND_ROUND_REQUIRED_FOR_AMBIGUITY')
            extra=reliable_vote(evidence.additional)  # strict additional 9 Boolean response contract
            yes,no=first.yes+extra.yes,first.no+extra.no
            value=(True if yes>=SECOND_ROUND_THRESHOLD else
                   False if no>=SECOND_ROUND_THRESHOLD else None)
            repeats=1
        self._retried_questions+=repeats
        self._teacher_responses+=VOTES_PER_QUESTION*(1+repeats)
        self._noise_disagreements+=min(yes,no)
        self._questions+=1
        self._journal.update(f'{yes},{no}|retry={repeats};'.encode())
        if value is None:
            self._still_ambiguous_after_retry+=repeats
            self._fault='TEACHER_EVIDENCE_AMBIGUOUS_AFTER_RETRY'
        return value

    def report(self):
        base=super().report()
        base['additional_nine_response_rounds']=self._retried_questions
        base['still_ambiguous_after_retry']=self._still_ambiguous_after_retry
        base['additional_teacher_responses']=9*self._retried_questions
        base['single_retry_limit_per_question']=True
        return base
