"""Concept Revision V1: challenge a stale learned rule, then learn an immutable replacement.

Bounded Boolean research only. Two pre-audited learned concepts are immutable.
The learner receives no teacher formulas, correct feature index, or prior failure
identity. New trusted target labels shrink a finite relational version space.
Invalidation is transitive; no old examples or replacement-label rows persist.
No claim of open-world meaning, reliable general causal diagnosis or neural learning.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

DOMAIN = tuple(product((False, True), repeat=8))
MAX_NEW_TARGET_LABELS = 24
MIN_NEW_TARGET_LABELS = 4


def _valid(x):
    return type(x) is tuple and len(x) == 8 and all(type(v) is bool for v in x)


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class RequestedProbe:
    state: tuple[bool, ...]
    candidate_yes: int
    candidate_no: int
    action_cost: int


class ConceptRevision:
    """Safe revision from verified learned sources using fixed-size rule versions.

    Assumes stable, already grounded 8 binary action properties and trusted labels.
    Anchor verification is independently priced. The generated repair is a new
    version; neither prior source nor the old incorrect concept is overwritten.
    """

    def __init__(self, sources: tuple, stale_concept, dependents: tuple[str, ...],
                 candidate_states: tuple[tuple[bool,...], ...],
                 audit_states: tuple[tuple[bool,...], ...]):
        if (type(sources) is not tuple or len(sources) != 2 or
            any(not hasattr(src,'fingerprint') or not hasattr(src,'verify_unchanged')
                or not hasattr(src,'predict') or len(src.features)!=8 for src in sources) or
            not hasattr(stale_concept,'fingerprint') or not hasattr(stale_concept,'predict')
            or type(dependents) is not tuple or not dependents or
            len(set(dependents)) != len(dependents)):
            raise ValueError('INVALID_IMMUTABLE_CONCEPT_GRAPH')
        if (len(candidate_states)!=48 or len(set(candidate_states))!=48 or
            len(audit_states)!=2 or len(set(audit_states))!=2 or
            set(candidate_states)&set(audit_states) or
            any(not _valid(x) for x in candidate_states+audit_states)):
            raise ValueError('INVALID_SEPARATE_PROBE_AND_AUDIT_POOLS')
        self.sources=sources
        self.stale_concept=stale_concept
        self.dependents=dependents
        self._fingerprints=tuple(x.fingerprint for x in sources)+(stale_concept.fingerprint,)
        self._candidate_states=candidate_states
        self._audit_states=audit_states
        self._source_tables=tuple(tuple(bool(s.predict(x)) for x in DOMAIN) for s in sources)
        self._old_table=tuple(bool(stale_concept.predict(x)) for x in DOMAIN)
        self._indices={x:i for i,x in enumerate(DOMAIN)}
        # Every two-input Boolean function is possible; neither input nor
        # truth-table is passed by the teacher. Merge output-equivalent variants.
        catalog={}
        for src_i,src in enumerate(sources):
            for raw_i in range(8):
                for four_bits in range(16):
                    signature=tuple(bool(four_bits & (1 << (2*int(self._source_tables[src_i][i])+int(x[raw_i]))))
                                    for i,x in enumerate(DOMAIN))
                    catalog.setdefault(signature, (src_i, raw_i, four_bits))
        self._catalog=catalog
        self._remaining=set(catalog)
        self._questions=[]   # Only transient query IDs, never labels or object feature rows in the exported belief.
        self._transcript=sha256(b'MENTRA_CONCEPT_REVISION_V1')
        self._anchors_valid=False
        self._anchored=False
        self._stale_detected=False
        self._audits=set()
        self._audit_failed=False
        self._status='UNVERIFIED_ANCHORS'

    def _verify_sources(self):
        for source in self.sources+(self.stale_concept,):
            source.verify_unchanged()
        if tuple(x.fingerprint for x in self.sources)+(self.stale_concept.fingerprint,)!=self._fingerprints:
            raise RuntimeError('FROZEN_KNOWLEDGE_CHANGED')

    def verify_anchors(self, source_labels: tuple[tuple[bool,bool],...],
                       anchor_states: tuple[tuple[bool,...], ...]):
        """Trusted teacher audits BOTH distinct source models at 8 states.

        Inputs are independent of target labels. Failure quarantines the affected
        source and descendants; it MUST NOT train a replacement from a bad base.
        """
        self._verify_sources()
        if self._anchored: raise RuntimeError('ANCHORS_ALREADY_TESTED')
        if (len(source_labels)!=8 or len(anchor_states)!=8 or
            len(set(anchor_states))!=8 or any(not _valid(x) for x in anchor_states)
            or any(type(row) is not tuple or len(row)!=2 or
                   any(type(y) is not bool for y in row) for row in source_labels)):
            raise ValueError('EIGHT_DUAL_CONCEPT_ANCHOR_CHECKS_REQUIRED')
        if set(anchor_states)&(set(self._candidate_states)|set(self._audit_states)):
            raise ValueError('ANCHOR_PROBE_LEAKAGE')
        self._anchored=True
        self._anchors_valid=all(source.predict(x)==answer
                               for x, answers in zip(anchor_states,source_labels)
                               for source,answer in zip(self.sources,answers))
        self._status='ANCHORS_PASSED' if self._anchors_valid else 'PARENT_OR_SIBLING_CONTRADICTION'
        return self._anchors_valid

    def _full_agreement(self):
        if not self._remaining:return False
        return len(self._remaining)==1

    def question(self):
        self._verify_sources()
        if not self._anchors_valid or self._audit_failed or self._full_agreement():return None
        if len(self._questions)>=MAX_NEW_TARGET_LABELS:
            self._status='BUDGET_EXHAUSTED';return None
        asked=set(self._questions)
        best=None
        for x in self._candidate_states:
            if x in asked:continue
            index=self._indices[x]
            yes=sum(signature[index] for signature in self._remaining)
            no=len(self._remaining)-yes
            if not yes or not no:continue
            cost=sum(x)
            # Maximizes worst-case hypothesis removal, with action cost as tie-break.
            key=(-min(yes,no),cost,tuple(int(v) for v in x))
            if best is None or key < best[0]:best=(key,RequestedProbe(x,yes,no,cost))
        if best is None:self._status='UNIDENTIFIABLE_WITH_PUBLIC_PROBES'
        return best[1] if best else None

    def observe(self, probe:RequestedProbe, answer:bool):
        self._verify_sources()
        if not self._anchors_valid or self._audit_failed:raise RuntimeError('UNTRUSTED_ANCHORS_OR_REJECTED_AUDIT')
        if type(answer) is not bool or type(probe) is not RequestedProbe or probe!=self.question():
            raise ValueError('UNSCHEDULED_OR_INVALID_TRUSTED_ANSWER')
        i=self._indices[probe.state]
        self._remaining={s for s in self._remaining if s[i]==answer}
        self._questions.append(probe.state)
        self._transcript.update(f'{i}:{int(answer)};'.encode())
        if self._old_table[i]!=answer:
            self._stale_detected=True
        if not self._remaining:self._status='OUTSIDE_REPRESENTABLE_RELATIONSHIP'
        elif self._full_agreement() and self._stale_detected:self._status='CANDIDATE_REPAIR_NEEDS_INDEPENDENT_AUDIT'
        elif self._full_agreement():self._status='OLD_BEHAVIOR_UNCHALLENGED'
        else:self._status='GATHERING_NEW_EVIDENCE'

    def audit(self,state:tuple[bool,...],answer:bool):
        self._verify_sources()
        if (not self._anchors_valid or not self._full_agreement()
                or len(self._questions)<MIN_NEW_TARGET_LABELS
                or state not in self._audit_states or state in self._audits or type(answer) is not bool):
            raise ValueError('INVALID_OR_UNREADY_INDEPENDENT_AUDIT')
        self._audits.add(state)
        i=self._indices[state]
        signature=next(iter(self._remaining))
        self._transcript.update(f'audit:{i}:{int(answer)};'.encode())
        if signature[i]!=answer:
            self._audit_failed=True
            self._status='NEW_RULE_FAILED_INDEPENDENT_AUDIT'
        elif len(self._audits)==2 and self._stale_detected:
            self._status='REPAIRED_WITH_QUARANTINE'
        elif len(self._audits)==2:
            self._status='NO_TARGET_CONTRADICTION_OBSERVED'

    @property
    def accepted(self):
        return (self._status=='REPAIRED_WITH_QUARANTINE' and self._anchors_valid and
                not self._audit_failed and self._full_agreement() and len(self._audits)==2)

    @property
    def revalidated_old(self):
        return (self._status=='NO_TARGET_CONTRADICTION_OBSERVED' and
                self._anchors_valid and not self._audit_failed and len(self._audits)==2 and
                self._full_agreement() and next(iter(self._remaining))==self._old_table)

    def predict(self,x:tuple[bool,...]):
        self._verify_sources()
        if not _valid(x):raise ValueError('INVALID_FEATURE_VECTOR')
        if not self.accepted:return None
        return bool(next(iter(self._remaining))[self._indices[x]])

    def definition(self):
        self._verify_sources()
        if not self.accepted:return {'status':self._status,'provisional':True}
        signature=next(iter(self._remaining))
        src_i,feat,truth_table=self._catalog[signature]
        return {'status':self._status,'source_concept':self.sources[src_i].name,
                'source_fingerprint':self.sources[src_i].fingerprint,
                'accompanying_feature':feat,
                'boolean_truth_table':f'{truth_table:04b}',
                'evidence_labels':len(self._questions),
                'independent_audit_labels':len(self._audits),
                'new_version_id':_digest({'source':self.sources[src_i].fingerprint,
                     'feature':feat,'table':truth_table,'trace':self._transcript.hexdigest()}),
                'old_target_snapshot_retained_for_provenance':True,
                'old_target_valid_for_prediction':False,
                'quarantined_concepts':(self.stale_concept.name,)+self.dependents,
                'retained_concepts':tuple(s.name for s in self.sources),
                'provisional':True}

    def report(self):
        self._verify_sources()
        return {'status':self._status,'anchors_tested':self._anchored,
                'anchors_valid':self._anchors_valid,'anchor_supervised_labels':16 if self._anchored else 0,
                'new_target_query_labels':len(self._questions),
                'new_target_probe_action_activations':sum(sum(x) for x in self._questions),
                'audit_supervised_labels':len(self._audits),
                'audit_action_activations':sum(sum(x) for x in self._audits),
                'remaining_functional_explanations':len(self._remaining),
                'stale_old_target_detected':self._stale_detected,
                'old_and_descendants_quarantined':self._stale_detected,
                'sources_unchanged':True,
                'accepted':self.accepted,
                'old_version_revalidated_within_grammar':self.revalidated_old,
                'saved_training_examples':0,
                'stored_query_labels':0,
                'transcript_digest':self._transcript.hexdigest()}


class SafeConceptRegistry:
    """Guarded runtime view of immutable learned concepts and their dependencies.

    Old snapshots survive only for provenance and explicit baseline evaluation;
    application predictions go through this registry and fail closed during
    verification, after contradictions, and for impacted descendants.
    """

    def __init__(self, revision: ConceptRevision, descendants: tuple, dependencies:dict[str,tuple[str,...]]):
        if not isinstance(revision,ConceptRevision) or len(descendants)!=len(revision.dependents):
            raise ValueError('INVALID_REVISION_REGISTRY')
        nodes={s.name:s for s in revision.sources}
        nodes[revision.stale_concept.name]=revision.stale_concept
        for expected,node in zip(revision.dependents,descendants):
            if node.name!=expected or node.name in nodes:
                raise ValueError('UNKNOWN_OR_DUPLICATE_DESCENDANT')
            nodes[node.name]=node
        if (not isinstance(dependencies,dict) or set(dependencies)!=set(nodes) or
            any(type(parents) is not tuple or any(p not in nodes or p==name for p in parents)
                for name,parents in dependencies.items())):
            raise ValueError('INVALID_DEPENDENCY_GRAPH')
        # Validate directed acyclic graph before any prediction is exposed.
        finished=set();visiting=set()
        def check(n):
            if n in visiting:raise ValueError('CYCLIC_KNOWLEDGE_DEPENDENCY')
            if n in finished:return
            visiting.add(n)
            for p in dependencies[n]:check(p)
            visiting.remove(n);finished.add(n)
        for n in nodes:check(n)
        self._nodes=nodes
        self._deps=dependencies
        self._revision=revision
        self._original={name:node.fingerprint for name,node in nodes.items()}
        self._descendants=self._dependents_of(revision.stale_concept.name)
        if not set(revision.dependents).issubset(self._descendants):
            raise ValueError('MISSING_DECLARED_DESCENDANT_DEPENDENCY')

    def _dependents_of(self,name):
        found=set()
        while True:
            next_set=found|{node for node,parents in self._deps.items()
                            if name in parents or any(p in found for p in parents)}
            if next_set==found:return found
            found=next_set

    def status(self,name):
        if name not in self._nodes:raise KeyError('UNKNOWN_KNOWLEDGE_NODE')
        self._revision._verify_sources()
        for n,obj in self._nodes.items():
            obj.verify_unchanged()
            if obj.fingerprint!=self._original[n]:raise RuntimeError('KNOWLEDGE_VERSION_TAMPERED')
        if not self._revision._anchors_valid:return 'UNVERIFIED_OR_FAILED_PARENT_ANCHORS'
        if name==self._revision.stale_concept.name:
            if self._revision.accepted:return 'ACTIVE_REVISED_VERSION'
            if self._revision.revalidated_old:return 'ACTIVE_REVALIDATED_OLD_VERSION'
            return 'QUARANTINED_OLD_VERSION' if self._revision._stale_detected else 'AWAITING_TARGET_CHECK'
        if name in self._descendants:
            return 'TAINTED_DESCENDANT_REQUIRES_OWN_RELEARNING' if self._revision._stale_detected else 'AWAITING_TARGET_CHECK'
        return 'ACTIVE_VERIFIED_UNCHANGED'

    def predict(self,name,x):
        state=self.status(name)
        if state=='ACTIVE_REVISED_VERSION':return self._revision.predict(x)
        if state=='ACTIVE_REVALIDATED_OLD_VERSION':return self._nodes[name].predict(x)
        if state=='ACTIVE_VERIFIED_UNCHANGED':return self._nodes[name].predict(x)
        return None

    def report(self):
        return {'nodes':{name:{'status':self.status(name),'original_sha256':self._original[name]}
                         for name in sorted(self._nodes)},
                'raw_old_snapshots_still_immutable':True,
                'old_target_used_for_application_predictions':False,
                'replacement_definition':self._revision.definition()}
