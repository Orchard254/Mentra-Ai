"""Evidence-driven construction of small Boolean concepts from streaming aggregates.

Research-only and non-neural. Raw observations are never retained. This model
maintains 1..max_arity *marginal sufficient statistics*, and synthesizes a
minimal DNF **on demand**, rather than storing observed objects or a fixed
library of labeled expressions. The observable feature vocabulary, operator
family, maximum arity and trusted labels still come from the experimenter.

This is not general semantic understanding, causal learning or reliable OOD
recognition. With small samples an apparently consistent DNF can be spurious.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

from mentra.concept_beliefs import _check_features, ConceptDefinition


def _all_subsets(n: int, arity: int):
    for k in range(arity + 1):
        yield from combinations(range(n), k)


def _index(bits: tuple[bool, ...]) -> int:
    i = 0
    for bit in bits:
        i = (i << 1) | int(bit)
    return i


def _compile_dnf(indices: tuple[int, ...], truth: tuple[bool, ...]):
    """Find minimum-literal DNF by covering observed full truth-table states.

    A clause is a conjunction of (global_feature_index, required_bool). An
    expression is a disjunction of clauses. Search is tiny (arity <=3) and
    uses no teacher labels beyond the accumulated truth table.
    """
    k = len(indices)
    assignments = tuple(product((False, True), repeat=k))
    positive = frozenset(i for i, y in enumerate(truth) if y)
    if not positive:
        return ()  # Contradiction / always False.
    options = []
    for pattern in product((None, False, True), repeat=k):
        covered = frozenset(i for i, values in enumerate(assignments)
                            if all(p is None or p == values[j]
                                   for j, p in enumerate(pattern)))
        if covered and covered <= positive:
            literals = tuple((indices[j], p) for j, p in enumerate(pattern)
                             if p is not None)
            options.append((covered, literals))
    options.sort(key=lambda v: (len(v[1]), v[1]))
    # Build the shortest expression by dynamic programming over covered positives.
    best = {frozenset(): ()}
    for _ in range(len(positive)):
        nxt = dict(best)
        for already, clauses in best.items():
            for covered, literals in options:
                if covered <= already:
                    continue
                new = already | covered
                trial = clauses + (literals,)
                key = lambda cs: (sum(len(c) for c in cs), len(cs), cs)
                if new not in nxt or key(trial) < key(nxt[new]):
                    nxt[new] = trial
        if nxt == best:
            break
        best = nxt
    if positive not in best:
        raise AssertionError("POSITIVE_TRUTH_TABLE_CANNOT_BE_COVERED")
    return best[positive]


@dataclass(frozen=True)
class ComposedRule:
    """Rules are synthesized expressions, not retrieved examples."""
    feature_names: tuple[str, ...]
    subset: tuple[int, ...]
    clauses: tuple[tuple[tuple[int, bool], ...], ...]
    minimum_cell_support: int
    observations: int

    def predict(self, features: tuple[bool, ...]) -> bool:
        _check_features(features, len(self.feature_names))
        return any(all(features[i] == condition for i, condition in clause)
                   for clause in self.clauses)

    def structure(self) -> dict:
        return {
            "type": "COMPOSED_DNF_HYPOTHESIS",
            "terms": [
                [{"property": self.feature_names[i], "equals": value}
                 for i, value in clause]
                for clause in self.clauses
            ],
            "observations": self.observations,
            "minimum_context_support": self.minimum_cell_support,
            "revision_is_possible": True,
        }

    def minimum_counterfactual(self, features: tuple[bool, ...]):
        """Smallest hypothetical observable flip that changes this rule."""
        _check_features(features, len(self.feature_names))
        before = self.predict(features)
        for count in range(1, len(features) + 1):
            for changed in combinations(range(len(features)), count):
                altered = list(features)
                for j in changed:
                    altered[j] = not altered[j]
                if self.predict(tuple(altered)) != before:
                    return tuple((self.feature_names[j], altered[j]) for j in changed)
        return None

    def in_words(self, name: str) -> str:
        if not self.clauses:
            expression = "no observed feature combination"
        else:
            expressions = []
            for clause in self.clauses:
                if not clause:
                    expressions.append("all observed conditions")
                else:
                    expressions.append(" AND ".join(
                        self.feature_names[i].replace("_", " ")
                        if b else "NOT " + self.feature_names[i].replace("_", " ")
                        for i, b in clause))
            expression = " OR ".join("(" + item + ")" for item in expressions)
        return (f"My revisable hypothesis for {name}: {expression}. "
                "It summarizes observed feedback, not verified causal meaning.")


class StreamingConceptComposer:
    """Grow compact compositional rules from fixed-size *marginal counts*.

    Counter footprint O(sum_{k=0..r} C(n,k) 2^k), independent of how many
    examples arrive. Counts cannot reconstruct the original observation order,
    so this learner cannot certify historical teacher-label corrections.
    """
    FORMAT = "MENTRA_COMPOSED_CONCEPT_MARGINALS_V2"

    def __init__(self, name: str, feature_names: tuple[str, ...], *,
                 max_arity: int = 3, min_context_support: int = 2,
                 min_observations: int = 20):
        if type(name) is not str or not name.strip():
            raise ValueError("CONCEPT_NAME_REQUIRED")
        if (not isinstance(feature_names, tuple) or not 2 <= len(feature_names) <= 8 or
                any(type(x) is not str or not x.isidentifier() for x in feature_names) or
                len(set(feature_names)) != len(feature_names)):
            raise ValueError("INVALID_FEATURE_SCHEMA")
        if type(max_arity) is not int or not 1 <= max_arity <= min(4, len(feature_names)):
            raise ValueError("INVALID_MAX_INTERACTION_ARITY")
        if type(min_context_support) is not int or not 1 <= min_context_support <= 20:
            raise ValueError("INVALID_MINIMUM_CONTEXT_SUPPORT")
        if type(min_observations) is not int or not 1 <= min_observations <= 1000:
            raise ValueError("INVALID_MINIMUM_OBSERVATIONS")
        self.name = name
        self.feature_names = feature_names
        self.max_arity = max_arity
        self.min_context_support = min_context_support
        self.min_observations = min_observations
        self.observations = 0
        self.corrections = 0
        self._subsets = tuple(_all_subsets(len(feature_names), max_arity))
        # Per-context aggregate [negative_count, positive_count], NOT a history.
        self._counts = {indices: [[0, 0] for _ in range(1 << len(indices))]
                        for indices in self._subsets}
        self._start_by_arity = [0] * (max_arity + 1)
        self._revision_requires_recheck = False

    def expand_capacity(self, next_arity: int) -> None:
        """Start tracking a NEW interaction order without replaying examples.

        Higher-order counters start empty. Existing lower-order knowledge is
        retained; the teacher must provide *fresh* observations to fill the
        new evidence gap. This action alone does not make a rule available.
        """
        if (type(next_arity) is not int or next_arity != self.max_arity + 1 or
                next_arity > min(4, len(self.feature_names)) or
                self.observations < self.min_observations or
                self.candidate() is not None or self._revision_requires_recheck):
            raise ValueError("INTERACTION_EXPANSION_NOT_EVIDENCE_JUSTIFIED")
        additions = tuple(combinations(range(len(self.feature_names)), next_arity))
        for subset in additions:
            self._counts[subset] = [[0, 0] for _ in range(1 << next_arity)]
        self._subsets += additions
        self._start_by_arity.append(self.observations)
        self.max_arity = next_arity

    @property
    def scalar_count_slots(self) -> int:
        return sum(2 * (1 << len(subset)) for subset in self._subsets)

    @staticmethod
    def _cell(features: tuple[bool, ...], indices: tuple[int, ...]):
        return _index(tuple(features[i] for i in indices))

    def observe(self, features: tuple[bool, ...], outcome: bool) -> None:
        _check_features(features, len(self.feature_names))
        if type(outcome) is not bool:
            raise TypeError("BOOLEAN_FEEDBACK_REQUIRED")
        for indices, cells in self._counts.items():
            cells[self._cell(features, indices)][int(outcome)] += 1
        self.observations += 1

    def correct(self, features: tuple[bool, ...], *, old_outcome: bool,
                new_outcome: bool) -> None:
        """Teacher-attested change; caller must authenticate its provenance."""
        _check_features(features, len(self.feature_names))
        if self.max_arity > 3:
            # No historical row IDs are retained, so an older event cannot
            # be reliably deducted from only the post-expansion statistics.
            raise RuntimeError("CORRECTION_AFTER_EXPANSION_REQUIRES_EXTERNAL_PROVENANCE")
        if type(old_outcome) is not bool or type(new_outcome) is not bool:
            raise TypeError("BOOLEAN_FEEDBACK_REQUIRED")
        if old_outcome == new_outcome or self.observations == 0:
            raise ValueError("INVALID_CORRECTION")
        # Reject without mutations if even one marginal can't subtract label.
        for indices, cells in self._counts.items():
            if cells[self._cell(features, indices)][int(old_outcome)] == 0:
                raise ValueError("NO_SUPPORT_FOR_TEACHER_CORRECTION")
        for indices, cells in self._counts.items():
            row = cells[self._cell(features, indices)]
            row[int(old_outcome)] -= 1
            row[int(new_outcome)] += 1
        self.corrections += 1
        self._revision_requires_recheck = True

    def _learn_rule(self) -> ComposedRule | None:
        if self.observations < self.min_observations:
            return None
        candidates = []
        for indices, cells in self._counts.items():
            supports = [sum(row) for row in cells]
            if min(supports) < self.min_context_support:
                continue  # Missing contexts: rule remains underdetermined.
            if any(row[0] and row[1] for row in cells):
                continue  # This projection cannot explain all known feedback.
            truth = tuple(row[1] > 0 for row in cells)
            clauses = _compile_dnf(indices, truth)
            rule = ComposedRule(self.feature_names, indices, clauses,
                                min(supports), self.observations)
            complexity = (len(indices), sum(len(c) for c in clauses),
                          len(clauses), indices, clauses)
            candidates.append((complexity, rule))
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])[1]

    def candidate(self) -> ComposedRule | None:
        # A correction invalidates an exact online audit: do not silently
        # continue claiming reliability on original ordering.
        return None if self._revision_requires_recheck else self._learn_rule()

    def rule_mistakes(self, conditions: tuple[tuple[int, bool], ...]) -> int:
        """Number of past errors of a *single conjunction* from aggregates."""
        key = tuple(i for i, _ in conditions)
        if (key not in self._counts or len(key) != len(set(key)) or
                key != tuple(sorted(key)) or
                any(type(v) is not bool for _, v in conditions)):
            raise ValueError("UNAVAILABLE_PREDICATE_INTERACTION")
        wrong = 0
        for mask, counts in enumerate(self._counts[key]):
            bits = tuple(bool((mask >> (len(key) - 1 - j)) & 1)
                         for j in range(len(key)))
            pred = all(bit == condition for bit, (_, condition) in zip(bits, conditions))
            wrong += counts[int(not pred)]
        return wrong

    def predict(self, features: tuple[bool, ...]) -> bool | None:
        _check_features(features, len(self.feature_names))
        rule = self.candidate()
        return None if rule is None else rule.predict(features)

    def ask_next(self, candidates: tuple[tuple[bool, ...], ...]) -> tuple[bool, ...]:
        """Request evidence for the least-observed interaction context.

        The caller owns candidate generation and avoids repeated observations.
        No prior object identities/feature rows are retained here.
        """
        if not isinstance(candidates, tuple) or not candidates:
            raise ValueError("EMPTY_INFORMATION_QUERY_POOL")
        for x in candidates:
            _check_features(x, len(self.feature_names))
        if len(set(candidates)) != len(candidates):
            raise ValueError("REPEATED_INFORMATION_QUERY")
        rule = self.candidate()
        if rule is not None:
            indexes = (rule.subset,)
        else:
            indexes = tuple(k for k in self._subsets if len(k) == self.max_arity)
        return min(candidates, key=lambda x: (
            min(sum(self._counts[k][self._cell(x, k)]) for k in indexes),
            tuple(int(b) for b in x)))

    def explain(self) -> str:
        rule = self.candidate()
        if self._revision_requires_recheck:
            return "Teacher correction changed my evidence: I need independent revalidation."
        if rule is None:
            return ("My current feature relationships cannot yet explain all "
                    "observations with sufficient support. I need new evidence "
                    "or a richer representation.")
        return rule.in_words(self.name)

    def export_belief(self) -> dict:
        return {
            "format": self.FORMAT,
            "name": self.name,
            "features": list(self.feature_names),
            "max_arity": self.max_arity,
            "min_context_support": self.min_context_support,
            "min_observations": self.min_observations,
            "observations": self.observations,
            "corrections": self.corrections,
            "revision_requires_recheck": self._revision_requires_recheck,
            "first_observation_by_arity": list(self._start_by_arity),
            "marginals": [[row[:] for row in self._counts[subset]] for subset in self._subsets],
        }

    @classmethod
    def from_belief(cls, payload: dict) -> "StreamingConceptComposer":
        required = {"format", "name", "features", "max_arity",
                    "min_context_support", "min_observations", "observations",
                    "corrections", "revision_requires_recheck",
                    "first_observation_by_arity", "marginals"}
        if not isinstance(payload, dict) or set(payload) != required or payload["format"] != cls.FORMAT:
            raise ValueError("INVALID_COMPOSITION_SNAPSHOT")
        f = payload["features"]
        if not isinstance(f, list):
            raise ValueError("INVALID_FEATURES")
        obj = cls(payload["name"], tuple(f), max_arity=payload["max_arity"],
                  min_context_support=payload["min_context_support"],
                  min_observations=payload["min_observations"])
        n = payload["observations"]
        corrections = payload["corrections"]
        revised = payload["revision_requires_recheck"]
        if (type(n) is not int or n < 0 or type(corrections) is not int or
                not 0 <= corrections <= n or type(revised) is not bool or
                (corrections > 0 and not revised)):
            raise ValueError("INVALID_COMPOSITION_COUNTERS")
        starts = payload["first_observation_by_arity"]
        if (not isinstance(starts, list) or len(starts) != obj.max_arity + 1 or
                any(type(v) is not int or not 0 <= v <= n for v in starts) or
                any(v != 0 for v in starts[:min(4, len(starts))]) or
                any(a > b for a, b in zip(starts, starts[1:]))):
            raise ValueError("INVALID_INTERACTION_EXPANSION_HISTORY")
        obj._start_by_arity = list(starts)
        counts = payload["marginals"]
        if not isinstance(counts, list) or len(counts) != len(obj._subsets):
            raise ValueError("INVALID_COMPOSITION_MARGINAL_SHAPE")
        positive_totals_by_arity = {}
        for subset, rows in zip(obj._subsets, counts):
            if not isinstance(rows, list) or len(rows) != (1 << len(subset)):
                raise ValueError("INVALID_COMPOSITION_CONTEXT_SHAPE")
            if any(not isinstance(row, list) or len(row) != 2 or
                   any(type(v) is not int or not 0 <= v <= n for v in row)
                   for row in rows):
                raise ValueError("INVALID_COMPOSITION_CELL_COUNTS")
            k = len(subset)
            if sum(sum(row) for row in rows) != n - starts[k]:
                raise ValueError("MARGINAL_TOTAL_DISAGREES_WITH_EVIDENCE_WINDOW")
            pos = sum(row[1] for row in rows)
            if k in positive_totals_by_arity and positive_totals_by_arity[k] != pos:
                raise ValueError("MARGINAL_LABEL_TOTALS_DISAGREE")
            positive_totals_by_arity[k] = pos
            obj._counts[subset] = [row[:] for row in rows]
        obj.observations = n
        obj.corrections = corrections
        obj._revision_requires_recheck = revised
        return obj

    def state_summary(self) -> dict:
        rule = self.candidate()
        return {
            "concept": self.name,
            "observations": self.observations,
            "marginal_scalar_count_slots": self.scalar_count_slots,
            "stored_raw_examples": 0,
            "maximum_interaction_arity": self.max_arity,
            "interaction_start_observations": list(self._start_by_arity),
            "learned_rule_present": rule is not None,
            "learned_rule_terms": len(rule.clauses) if rule else 0,
            "correction_requires_revalidation": self._revision_requires_recheck,
        }


class EvolvingConcept:
    FORMAT = "MENTRA_EVOLVING_CONCEPT_V1"

    """Replace a contradicted conjunction with a learned composed expression.

    The original guarded learner remains available. Aggregate statistics have
    been updated from the *same stream* without replaying old observations.
    """
    def __init__(self, name: str, feature_names: tuple[str, ...]):
        from mentra.concept_guardrails import GuardedConceptBelief
        self._base = GuardedConceptBelief(name, feature_names)
        self._composer = StreamingConceptComposer(name, feature_names)

    def observe(self, features: tuple[bool, ...], outcome: bool) -> None:
        self._base.observe(features, outcome)
        self._composer.observe(features, outcome)

    def correct(self, features: tuple[bool, ...], *, old_outcome: bool,
                new_outcome: bool) -> None:
        # Validate both sides before mutating; original guard's correction
        # always requires fresh diagnostic validation afterwards.
        self._base._belief._check(features)
        if self._composer.max_arity > 3:
            raise RuntimeError("CORRECTION_AFTER_EXPANSION_REQUIRES_EXTERNAL_PROVENANCE")
        if type(old_outcome) is not bool or type(new_outcome) is not bool:
            raise TypeError("BOOLEAN_FEEDBACK_REQUIRED")
        if self._composer.observations == 0 or old_outcome == new_outcome:
            raise ValueError("INVALID_CORRECTION")
        for subset, cells in self._composer._counts.items():
            if cells[self._composer._cell(features, subset)][int(old_outcome)] == 0:
                raise ValueError("NO_SUPPORT_FOR_TEACHER_CORRECTION")
        self._base.correct(features, old_outcome=old_outcome, new_outcome=new_outcome)
        self._composer.correct(features, old_outcome=old_outcome, new_outcome=new_outcome)

    def _is_expanded(self) -> bool:
        candidate = self._composer.candidate()
        if candidate is None:
            return False
        belief = self._base._belief
        best = max(range(belief.hypothesis_count), key=lambda i: belief._scores[i])
        conditions = tuple((p.index, p.value) for p in belief._hypotheses[best].predicates)
        return self._composer.rule_mistakes(conditions) >= 2

    def _unsupported_composition(self) -> bool:
        return (self._composer.observations >= self._composer.min_observations
                and self._composer.candidate() is None)

    def define(self) -> dict:
        if self._composer._revision_requires_recheck:
            return {"status": "EVIDENCE_REAUDIT_REQUIRED",
                    "words": "Teacher correction invalidated my earlier reliability check; revalidation is required."}
        if self._unsupported_composition():
            return {"status": "NO_SUPPORTED_COMPOSITION",
                    "words": ("My observed evidence cannot yet be explained by "
                              "a supported relationship of up to three properties. "
                              "It may be sparse, noisy or need new features.")}
        if self._is_expanded():
            return {"status":"PROVISIONAL_COMPOSED_DEFINITION",
                    "expression":self._composer.candidate().structure(),
                    "words":self._composer.explain()}
        base = self._base.define()
        return {"status":base.status, "words":self._base.explain()}

    def predict(self, features: tuple[bool, ...]) -> bool | None:
        _check_features(features, len(self._base._belief.feature_names))
        if self._unsupported_composition():
            return None
        if self._is_expanded():
            return self._composer.predict(features)
        return self._base.predict(features)

    def ask_next(self, candidates: tuple[tuple[bool, ...], ...]) -> tuple[bool, ...]:
        return self._composer.ask_next(candidates)

    def expand_capacity(self, next_arity: int) -> None:
        self._composer.expand_capacity(next_arity)

    def minimum_counterfactual(self, features: tuple[bool, ...]):
        _check_features(features, len(self._base._belief.feature_names))
        if self._unsupported_composition():
            return None
        if self._is_expanded():
            return self._composer.candidate().minimum_counterfactual(features)
        if self._base.fit_status() in {"MODEL_FIT_MISMATCH_SUSPECTED", "EVIDENCE_REAUDIT_REQUIRED"}:
            return None
        return self._base._belief.minimum_counterfactual(features)

    def export_belief(self) -> dict:
        return {"format": self.FORMAT,
                "base": self._base.export_belief(),
                "composition": self._composer.export_belief()}

    @classmethod
    def from_belief(cls, payload: dict) -> "EvolvingConcept":
        from mentra.concept_guardrails import GuardedConceptBelief
        if (not isinstance(payload, dict) or
                set(payload) != {"format", "base", "composition"} or
                payload["format"] != cls.FORMAT):
            raise ValueError("INVALID_EVOLVING_CONCEPT_SNAPSHOT")
        base = GuardedConceptBelief.from_belief(payload["base"])
        composed = StreamingConceptComposer.from_belief(payload["composition"])
        if (base._belief.concept_name != composed.name or
                base._belief.feature_names != composed.feature_names or
                base.observations != composed.observations or
                base._corrections != composed.corrections):
            raise ValueError("EVOLVING_CONCEPT_COMPONENTS_DISAGREE")
        obj = cls(composed.name, composed.feature_names)
        obj._base = base
        obj._composer = composed
        return obj

    def state_summary(self) -> dict:
        base = self._base.state_summary()
        comp = self._composer.state_summary()
        return {"status":self.define()["status"],
                "stored_raw_examples":0,
                "observations":self._composer.observations,
                "base_hypothesis_slots":base["scalar_belief_slots"],
                "interaction_aggregate_slots":comp["marginal_scalar_count_slots"],
                "composed_rule_active":self._is_expanded()}
