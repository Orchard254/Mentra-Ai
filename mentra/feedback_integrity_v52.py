"""V52 developmental safety wrapper for V51's parity graph.

Only the observed action/feedback records determine which verifier answers are
structural bridges. A bridge receives two NEW independent verifier observations
of the same (left,right,channel) claim. These are charged, not inferred free.
A nonbridge disagreement with other graph evidence is refused rather than
silently resolving which signed edge to trust. This is not a general-purpose
Byzantine-resistant verifier, and assumes at most one corrupted answer among
three independent measurements of each challenged bridge.
"""
from __future__ import annotations
from dataclasses import dataclass
from .discovered_binding_v51 import discover, infer_swap_pair, UnsupportedGrammar, _row
from .verifier_graph_v47 import ParityUnionFind, ContradictoryFeedback

class UncorroboratedFeedback(ValueError):
    pass


@dataclass(frozen=True)
class ChallengePlan:
    bridge_indices: tuple[int, ...]
    cycle_indices: tuple[int, ...]
    initial_verifier_bits: int
    extra_verifier_bits_required: int


def plan_challenges(transitions, feedback):
    """Use graph topology only: never access an original truth label."""
    if not isinstance(transitions,(list,tuple)) or not isinstance(feedback,(list,tuple)):
        raise UnsupportedGrammar('INVALID_RECORD_POOLS')
    if not transitions or not feedback:
        raise UnsupportedGrammar('EMPTY_POOLS')
    actions=[]
    for record in transitions:
        if len(record)!=4 or type(record[3]) is not int or record[3] not in range(4):
            raise UnsupportedGrammar('BAD_ACTION_RECORD')
        b,a,c,j=record
        infer_swap_pair(b,a,c)
        actions.append((_row(b),_row(a)))
    records=[]
    for row in feedback:
        if len(row)!=4 or type(row[2]) is not int or row[2] not in range(4) or type(row[3]) is not int or row[3] not in (0,1):
            raise UnsupportedGrammar('BAD_VERIFIER_RECORD')
        records.append((_row(row[0]),_row(row[1]),row[2]))
    bridge=[];cycle=[]
    for skip,(u,v,channel) in enumerate(records):
        uf=ParityUnionFind()
        for a,b in actions:uf.connect(a,b,0)
        for k,(a,b,j) in enumerate(records):
            if j==channel and k!=skip:uf.connect(a,b,0)
        # Do NOT infer labels using the possibly corrupted requested edge.
        if uf.find(u)[0]==uf.find(v)[0]:cycle.append(skip)
        else:bridge.append(skip)
    return ChallengePlan(tuple(bridge),tuple(cycle),len(records),2*len(bridge))


def verified_discover(transitions, feedback, confirmations, *, require_full_budget=False):
    """Fail closed without the exact two independently requested bridge bits.

    confirmations: {original_verifier_index: (new_answer_1, new_answer_2)}.
    The caller obtains these from a fresh verifier service / simulated oracle;
    the model must never get teacher factor labels or test-set outcomes.
    """
    plan=plan_challenges(transitions,feedback)
    if type(confirmations) is not dict or set(confirmations)!=set(plan.bridge_indices):
        raise UncorroboratedFeedback('MISSING_OR_EXTRA_INDEPENDENT_QUERIES')
    repaired=list(feedback)
    changed=[]
    for i in plan.bridge_indices:
        answers=confirmations[i]
        if not isinstance(answers,(list,tuple)) or len(answers)!=2 or any(type(e) is not int or e not in (0,1) for e in answers):
            raise UncorroboratedFeedback('INVALID_CONFIRMATION_BITS')
        if answers[0]!=answers[1]:
            raise UncorroboratedFeedback('CHALLENGE_DISAGREEMENT')
        a,b,j,old=repaired[i]
        if old!=answers[0]:changed.append(i)
        # Majority of three is the double confirmation if they match.
        repaired[i]=(a,b,j,answers[0])
    try:
        parser=discover(transitions,tuple(repaired),require_full_budget=require_full_budget)
    except (ContradictoryFeedback, UnsupportedGrammar) as exc:
        raise UncorroboratedFeedback('INCONSISTENT_OR_UNIDENTIFIABLE_GRAPH') from exc
    return parser,{'initial_verifier_bits':plan.initial_verifier_bits,
                   'extra_independent_verifier_bits':plan.extra_verifier_bits_required,
                   'total_paid_verifier_bits':plan.initial_verifier_bits+plan.extra_verifier_bits_required,
                   'bridge_queries':len(plan.bridge_indices),
                   'cycle_corroborated_queries':len(plan.cycle_indices),
                   'repaired_bridge_indices':tuple(changed),
                   'original_answer_replacements':len(changed),
                   'training_neural_parameters':0,
                   'corruption_model':'at most one wrong answer per triple, independent confirmations'}
