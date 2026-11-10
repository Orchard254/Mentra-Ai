"""V37: explicit contracts for reuse of a frozen, *already trained* route.

Only a finite, named input schema and static, truthful current-task labels are
covered. In particular, a statistical quality certificate is NOT exact skill
identity. Inputs with untrained vocabulary/syntax fail closed before routing.

No teacher truth is used to choose a candidate or the randomized query indices.
Caller must fix the route and selection indices before calling this function.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class ReuseContract:
    kind: str  # 'exact' or 'quality'
    minimum_accuracy: float = 0.96
    max_false_acceptance_probability: float = 0.05

    def __post_init__(self):
        if self.kind not in ('exact', 'quality'):
            raise ValueError('BAD_CONTRACT_KIND')
        if self.kind == 'quality' and not (0 < self.minimum_accuracy < 1):
            raise ValueError('QUALITY_MUST_BE_BELOW_ONE_USE_EXACT_CONTRACT')
        if not (0 < self.max_false_acceptance_probability < 1):
            raise ValueError('BAD_ERROR_PROBABILITY')


@dataclass(frozen=True)
class KnownInputSchema:
    """Explicit human-provided synthetic-language support, NOT learned meaning."""
    nouns: tuple[int, ...] = tuple(range(16, 24))
    verbs: tuple[int, ...] = tuple(range(24, 28))
    voices: tuple[int, ...] = (2, 3)
    polarities: tuple[int, ...] = (4, 5)
    tenses: tuple[int, ...] = (6, 7)
    questions: tuple[int, ...] = (8, 9, 10, 11, 12, 28, 29, 30, 31)

    def reason_unsupported(self, tokens: Sequence[int]) -> str | None:
        if len(tokens) != 8 or tokens[0] != 1:
            return 'UNSUPPORTED_SENTENCE_SHAPE'
        for index, allowed, reason in (
            (1, self.voices, 'UNSEEN_VOICE'),
            (2, self.nouns, 'UNSEEN_NOUN'),
            (3, self.verbs, 'UNSEEN_VERB'),
            (4, self.nouns, 'UNSEEN_NOUN'),
            (5, self.polarities, 'UNSEEN_POLARITY'),
            (6, self.tenses, 'UNSEEN_TENSE'),
            (7, self.questions, 'UNSEEN_QUESTION'),
        ):
            if tokens[index] not in allowed:
                return reason
        if tokens[2] == tokens[4]:
            return 'UNSUPPORTED_EQUAL_NOUNS'
        return None


def hypergeom_zero_miss(population: int, errors: int, drawn: int) -> float:
    """P(no errors in k draws without replacement), stable product formula."""
    if not all(type(x) is int for x in (population, errors, drawn)) or not (
        0 <= errors <= population and 0 <= drawn <= population
    ):
        raise ValueError('BAD_HYPERGEOMETRIC_PARAMETERS')
    if drawn > population-errors:
        return 0.0
    value = 1.0
    for j in range(drawn):
        value *= (population-errors-j)/(population-j)
    return value


def independent_verification_size(remaining: int, forbidden_errors: int, alpha: float) -> int:
    """Sample size for zero-mismatch acceptance of a fixed selected route.

    The first selected phase has observed zero errors. With >=forbidden_errors
    errors remaining, chance of missing all in a uniform random draw <=alpha.
    When forbidden_errors exceeds remaining, a bad route is impossible given
    the passed selection phase, and no extra labels are required.
    """
    if type(remaining) is not int or type(forbidden_errors) is not int or (
        remaining < 0 or forbidden_errors < 1 or not 0 < alpha < 1
    ):
        raise ValueError('BAD_SAMPLE_SIZE_ARGUMENT')
    if forbidden_errors > remaining:
        return 0
    for n in range(remaining + 1):
        if hypergeom_zero_miss(remaining, forbidden_errors, n) <= alpha:
            return n
    raise AssertionError('FULL_CENSUS_MUST_WORK')


def verify_reuse(
    *,
    inputs: Mapping[str, Sequence[Sequence[int]]],
    predicted: Mapping[str, Sequence[int]],
    teacher: Callable[[str, int], int],
    selection: Mapping[str, Sequence[int]],
    contract: ReuseContract,
    independent_seed: str,
    schema: KnownInputSchema = KnownInputSchema(),
) -> dict:
    """Teacher-blind finite-pool verification with explicit refusal semantics.

    A callback is invoked only for selected indices. The candidate's predictions,
    input splits, and *selection indices* must be fixed prior to this call.
    In the quality case, a fresh deterministic RNG samples remaining examples,
    independently of candidate and selection. The reported probability applies
    separately to each split, with the sum bounded by alpha, conditional on
    static truthful labels and a fixed candidate.
    """
    if not isinstance(independent_seed, str) or not independent_seed:
        raise ValueError('INVALID_CERTIFICATION_SEED')
    if set(inputs) != {'train', 'val'} or set(predicted) != set(inputs) or set(selection) != set(inputs):
        raise ValueError('MISSING_SPLIT')
    planned: dict[str, list[int]] = {}
    for split in ('train', 'val'):
        xs, preds = inputs[split], predicted[split]
        if not xs or len(xs) != len(preds):
            raise ValueError('BAD_PREDICTION_LENGTH')
        if any(type(x) is not int or x not in range(5) for x in preds):
            raise ValueError('BAD_POINTER_PREDICTION')
        for row in xs:
            why = schema.reason_unsupported(row)
            if why is not None:
                return {'decision':'EXPAND_REPRESENTATION', 'reason':why,
                        'queried_labels':0, 'asked':(), 'certificate':None}
        selected = list(selection[split])
        if len(set(selected)) != len(selected) or any(
            type(i) is not int or i not in range(len(xs)) for i in selected
        ):
            raise ValueError('INVALID_SELECTED_INDICES')
        planned[split] = selected
    asked: list[dict] = []
    asked_ids: dict[str, set[int]] = {'train':set(), 'val':set()}
    def ask(split: str, index: int) -> bool:
        answer = teacher(split, index)
        if type(answer) is not int or answer not in range(5):
            raise ValueError('INVALID_TEACHER_LABEL')
        asked.append({'split':split,'index':index,'expected':int(predicted[split][index]),'observed':answer})
        asked_ids[split].add(index)
        return predicted[split][index] == answer
    def rejected():
        return {'decision':'LEARN_NEW','reason':'OBSERVED_CONTRADICTION',
                'queried_labels':len(asked),'asked':tuple(asked),'certificate':None}
    for split in ('train','val'):
        for i in planned[split]:
            if not ask(split,i):
                return rejected()
    sizes: dict[str,int] = {}
    if contract.kind == 'exact':
        for split in ('train','val'):
            for i in range(len(inputs[split])):
                if i not in asked_ids[split] and not ask(split,i):
                    return rejected()
            sizes[split] = len(inputs[split]) - len(planned[split])
    else:
        # A fixed route with >allowed errors in either *entire* split is bad.
        # Since the selection phase had zero errors, the forbidden number is
        # also the minimum number in the unqueried remainder.
        for split in ('train','val'):
            n = len(inputs[split])
            forbidden = math.floor((1-contract.minimum_accuracy)*n + 1e-10) + 1
            remaining = [i for i in range(n) if i not in asked_ids[split]]
            needed = independent_verification_size(
                len(remaining), forbidden, contract.max_false_acceptance_probability/2
            )
            sizes[split] = needed
            rng = random.Random(f'MENTRA_V37_INDEPENDENT|{independent_seed}|{split}')
            rng.shuffle(remaining)
            for i in remaining[:needed]:
                if not ask(split,i):
                    return rejected()
    return {'decision':'REUSE','reason':('EXACT_FINITE_POOL' if contract.kind == 'exact'
                                      else 'BOUNDED_QUALITY_FINITE_POOL'),
            'queried_labels':len(asked),'asked':tuple(asked),
            'certificate':{'kind':contract.kind,
                           'minimum_accuracy':1.0 if contract.kind=='exact' else contract.minimum_accuracy,
                           'false_acceptance_probability_bound':0.0 if contract.kind=='exact'
                              else contract.max_false_acceptance_probability,
                           'independent_additional_samples':sizes,
                           'scope':'static known train+validation pools only'}}


def guard_inference(tokens: Sequence[int], schema: KnownInputSchema = KnownInputSchema()) -> str:
    """An accepted prior route may not silently answer outside supported inputs."""
    return 'REUSE_ALLOWED_DOMAIN' if schema.reason_unsupported(tokens) is None else 'ABSTAIN_UNSUPPORTED_DOMAIN'
