"""Research-only upstream lineage graph for empirical concept verification.

A physical sensor ID is not an independence guarantee. Two devices may share
firmware, a data feed, processing infrastructure or a trust root. This layer
refuses to count such correlated measurements as two independent witnesses.

The manifest is externally asserted, not signed or discovered; deliberate
omission of a common ancestor can still defeat the system.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from mentra.causal_evidence import IndependentEvidenceRepair, MeasurementChannel, SourceClaim


@dataclass(frozen=True)
class DependencyNode:
    name: str
    parents: tuple[str, ...]

    def __post_init__(self):
        if type(self.name) is not str or not self.name.isidentifier():
            raise ValueError('INVALID_PROVENANCE_NODE')
        if type(self.parents) is not tuple or any(type(p) is not str or not p.isidentifier()
                                                  for p in self.parents):
            raise ValueError('INVALID_PROVENANCE_PARENTS')
        if len(set(self.parents)) != len(self.parents):
            raise ValueError('DUPLICATE_PARENT_EDGE')


class ProvenanceGraph:
    """Immutable declared DAG and transitive upstream trust-root closure."""
    def __init__(self, nodes: tuple[DependencyNode, ...]):
        if type(nodes) is not tuple or not nodes or any(type(x) is not DependencyNode for x in nodes):
            raise ValueError('PROVENANCE_GRAPH_REQUIRED')
        self._parents = {x.name: x.parents for x in nodes}
        if len(self._parents) != len(nodes):
            raise ValueError('DUPLICATE_NODE')
        if any(parent not in self._parents for deps in self._parents.values() for parent in deps):
            raise ValueError('UNKNOWN_PROVENANCE_PARENT')
        stack, done = set(), {}
        def visit(key):
            if key in stack:
                raise ValueError('CYCLIC_PROVENANCE_CLAIM')
            if key in done:
                return done[key]
            stack.add(key)
            parents = self._parents[key]
            roots = set().union(*(visit(p) for p in parents)) if parents else {key}
            stack.remove(key)
            done[key] = frozenset(roots)
            return done[key]
        for key in self._parents:
            visit(key)
        self._roots = done
        self.fingerprint = sha256(json.dumps(self._parents, sort_keys=True,
                                            separators=(',', ':')).encode()).hexdigest()

    def roots(self, node: str) -> frozenset[str]:
        if node not in self._roots:
            raise ValueError('UNKNOWN_PROVENANCE_NODE')
        return self._roots[node]

    def connected_sources(self, sources: tuple[str, ...]) -> dict[str, str]:
        if type(sources) is not tuple or len(set(sources)) != len(sources):
            raise ValueError('DUPLICATE_PROVENANCE_SOURCES')
        for source in sources:self.roots(source)
        components = {source: source for source in sources}
        def root(s):
            while components[s] != s:
                s = components[s]
            return s
        for i, left in enumerate(sources):
            for right in sources[i+1:]:
                if self.roots(left) & self.roots(right):
                    a, b = root(left), root(right)
                    if a != b:
                        components[max(a,b)] = min(a,b)
        return {s: 'root_component_'+root(s) for s in sources}


class RootAwareCausalRepair(IndependentEvidenceRepair):
    """Reject common declared physical ancestry; dedupe copied source claims.

    Identifying *reported* lineage is useful but cannot authenticate it. The
    engine still needs real independent physical experiments to verify truth.
    """
    def __init__(self, channels: tuple[MeasurementChannel, MeasurementChannel],
                 provenance: ProvenanceGraph, source_ids: tuple[str, ...], *, old_signature=None):
        if type(provenance) is not ProvenanceGraph:
            raise ValueError('PROVENANCE_DAG_REQUIRED')
        self._provenance = provenance
        if any(c.name not in provenance._roots for c in channels):
            raise ValueError('PHYSICAL_CHANNEL_HAS_NO_DECLARED_DEPENDENCIES')
        self._roots_A = provenance.roots(channels[0].name)
        self._roots_B = provenance.roots(channels[1].name)
        self._source_component = provenance.connected_sources(source_ids)
        super().__init__(channels, old_signature=old_signature)
        if self._roots_A & self._roots_B:
            self._quarantine('UPSTREAM_PHYSICAL_DEPENDENCY_SHARED')

    def add_claim(self, claim: SourceClaim):
        if type(claim) is not SourceClaim or claim.source not in self._source_component:
            raise ValueError('SOURCE_NOT_IN_FROZEN_PROVENANCE_MANIFEST')
        # An inserted source's self-asserted lineage is ignored; use the
        # predeclared DAG's transitive connected-component lineage instead.
        normalized = SourceClaim(claim.source, self._source_component[claim.source],
                                 claim.signature)
        super().add_claim(normalized)

    def report(self):
        r = super().report()
        r.update({'provenance_graph_sha256':self._provenance.fingerprint,
                  'physical_upstream_roots_A':sorted(self._roots_A),
                  'physical_upstream_roots_B':sorted(self._roots_B),
                  'physical_upstream_overlap':sorted(self._roots_A & self._roots_B),
                  'independence_claim_is_authenticated':False,
                  'independence_claim_is_proven_by_metadata_alone':False,
                  'source_upstream_groups':dict(sorted(self._source_component.items()))})
        return r
