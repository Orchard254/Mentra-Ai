"""Prospective CPU study contract and deterministic TRAIN-only sampler.

Research-only, zero-optimizer preflight. Not a runner. In particular, none of
these public configuration values constitutes the owner's authorization to
train a neural model, run a Foundation baseline, use terminal test keys, or
modify prior registration. Attempting to start training fails closed.

Intent: Stage A = rule-family meta-learning and *zero-shot* development tests.
Stage B = continual parameter updates/retention (different future protocol).
Stage A success cannot be reported as continual learning.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
from random import Random
import json

from mentra.relation_study_v2 import (
    DEMONSTRATION_COUNTS, SELECTION_GEOMETRIES, TRAIN_GEOMETRIES,
    make_case, split,
)

STUDY = "MENTRA_V2_STAGE_A_DEV_PREFLIGHT_ONLY"
SOURCE = Path(__file__).resolve().parent / "relation_study_v2.py"
ARM_NAMES = (
    "shared_source_pretrain",       # proposed neural model (unexecuted)
    "shuffled_target_pretrain",     # same architecture/budget negative control
    "random_untrained",             # forward-only initialization reference
    "symbolic_analytic_oracle",     # non-neural upper reference
    "last_demonstration_copy",      # trivial non-neural baseline
)
NEURAL_TRAIN_ARMS = ARM_NAMES[:2]
SEEDS = (5201, 5202, 5203, 5204, 5205)


@dataclass(frozen=True, order=True)
class TrainCaseKey:
    u: int
    v: int
    c: int
    geometry: str
    demonstrations: int


@dataclass(frozen=True)
class TrialProposal:
    version: str = STUDY
    batch_size: int = 64
    epochs: int = 8
    source_model_parameters: int = 16588
    owner_approved: bool = False
    terminal_is_private: bool = False
    training_authorized: bool = False
    stage: str = "A_ZERO_SHOT_META_TRANSFER"
    optimizer: str = "NOT_SELECTED_OR_AUTHORIZED"
    train_arm_names: tuple[str, ...] = NEURAL_TRAIN_ARMS
    seed_ids: tuple[int, ...] = SEEDS

    def __post_init__(self):
        # This is only a design proposal. Never allow a caller to bypass the
        # permission gate by changing booleans, optimizer or stage.
        if (self.version != STUDY or self.owner_approved or self.terminal_is_private
                or self.training_authorized or self.optimizer != "NOT_SELECTED_OR_AUTHORIZED"
                or self.stage != "A_ZERO_SHOT_META_TRANSFER"):
            raise PermissionError("PROSPECTIVE_ONLY_EXPERIMENT_NOT_AUTHORIZED")
        if (self.batch_size != 64 or self.epochs != 8
                or self.source_model_parameters != 16588
                or self.train_arm_names != NEURAL_TRAIN_ARMS
                or self.seed_ids != SEEDS):
            raise ValueError("PROPOSED_STUDY_GRID_CHANGED")


def train_keys() -> tuple[TrainCaseKey, ...]:
    """Enumerate only original V2 *train* laws. No selection or reserve rows."""
    law_pairs = split().train
    keys = tuple(
        TrainCaseKey(u, v, c, geometry, demos)
        for u, v in law_pairs
        for c in range(12)
        for geometry in TRAIN_GEOMETRIES
        for demos in DEMONSTRATION_COUNTS
    )
    if len(keys) != 10368 or len(set(keys)) != len(keys):
        raise AssertionError("TRAIN_GRID_MISSING_OR_DUPLICATE_KEYS")
    if any((key.u, key.v) not in law_pairs for key in keys):
        raise AssertionError("TRAIN_GRID_LEAKAGE")
    return keys


def planned_epoch(seed: int, epoch: int, proposal: TrialProposal | None = None
                  ) -> tuple[TrainCaseKey, ...]:
    """Unbiased deterministic shuffle: each train key appears *once* per epoch.

    The seed and epoch only affect order, not which laws/inputs occur in train.
    Control-plane keys include coefficients; the neural model must never see
    these fields. Only canonical case-to-tensor conversion is allowed.
    """
    proposal = proposal or TrialProposal()
    if type(seed) is not int or seed not in proposal.seed_ids:
        raise ValueError("SEED_OUTSIDE_EXPLORATORY_SET")
    if type(epoch) is not int or not 0 <= epoch < proposal.epochs:
        raise ValueError("EPOCH_OUTSIDE_PROPOSAL")
    # The neural tensor boundary cannot stack different demo counts in one
    # batch. Mix batches, not individual 3-demo and 6-demo samples.
    keys = train_keys()
    batches = []
    for count in DEMONSTRATION_COUNTS:
        members = [key for key in keys if key.demonstrations == count]
        salt = f"{STUDY}|seed:{seed}|epoch:{epoch}|demos:{count}"
        Random(int.from_bytes(sha256(salt.encode()).digest(), "big")).shuffle(members)
        if len(members) % proposal.batch_size:
            raise AssertionError("DEMO_COUNT_STRATUM_NOT_DIVISIBLE_BY_BATCH")
        batches.extend(tuple(members[i:i + proposal.batch_size])
                       for i in range(0, len(members), proposal.batch_size))
    salt = f"{STUDY}|seed:{seed}|epoch:{epoch}|batch-order"
    Random(int.from_bytes(sha256(salt.encode()).digest(), "big")).shuffle(batches)
    flattened = tuple(key for batch in batches for key in batch)
    if len(flattened) != len(keys) or set(flattened) != set(keys):
        raise AssertionError("TRAINING_ORDER_LOST_OR_DUPLICATED_CASE")
    return flattened


def planned_batches(seed: int, epoch: int,
                    proposal: TrialProposal | None = None) -> tuple[tuple[TrainCaseKey, ...], ...]:
    """Canonical optimizer batch proposals, all homogeneous in 3/6 demos.

    Source and shuffled-target arms MUST use these same batches for a paired
    seed. No actual optimizer is instantiated or stepped by this helper.
    """
    proposal = proposal or TrialProposal()
    stream = planned_epoch(seed, epoch, proposal)
    width = proposal.batch_size
    result = tuple(tuple(stream[i:i + width])
                   for i in range(0, len(stream), width))
    if len(result) != 162 or any(len(group) != width or
                                 len({key.demonstrations for key in group}) != 1
                                 for group in result):
        raise AssertionError("INVALID_PROPOSED_OPTIMIZER_BATCHES")
    return result


def canonical_train_case(key: TrainCaseKey):
    """Never expose evaluation or fabricated law keys through this materializer."""
    if not isinstance(key, TrainCaseKey):
        raise TypeError("TRAIN_KEY_REQUIRED")
    if (key.u, key.v) not in split().train:
        raise PermissionError("NONTRAIN_LAW_NOT_PERMITTED")
    if key.geometry not in TRAIN_GEOMETRIES:
        raise PermissionError("NONTRAIN_GEOMETRY_NOT_PERMITTED")
    if key.demonstrations not in DEMONSTRATION_COUNTS:
        raise ValueError("UNKNOWN_DEMONSTRATION_COUNT")
    return make_case("train", (key.u, key.v, key.c), key.geometry,
                     key.demonstrations)


def proposed_costs(proposal: TrialProposal | None = None) -> dict:
    """ESTIMATES ONLY, deliberately not observed results."""
    proposal = proposal or TrialProposal()
    cases = len(train_keys())
    if cases % proposal.batch_size != 0:
        raise AssertionError("SOURCE_BATCH_NOT_EXACT_DIVISOR")
    n_steps = proposal.epochs * (cases // proposal.batch_size)
    n_exposures = proposal.epochs * cases
    return {
        "status": "PROPOSED_MAXIMUM_NOT_OBSERVED",
        "candidate_train_rows_per_epoch": cases,
        "epochs": proposal.epochs,
        "batch_size": proposal.batch_size,
        "candidate_exposures_per_training_arm_per_seed": n_exposures,
        "candidate_optimizer_steps_per_training_arm_per_seed": n_steps,
        "neural_training_arms": list(proposal.train_arm_names),
        "development_prediction_rows_per_evaluation": 1536,
        "development_known_layout_rows": 768,
        "development_new_layout_rows": 768,
        "evaluations_excluded_from_optimizer_sample_count": True,
        "final_terminal_predictions": None,
    }


@dataclass(frozen=True)
class CostRecord:
    """Actual measured costs (when future authorized study exists), NOT a gate.

    Pretraining is never discounted from cumulative cost. Predictions on
    earlier skills can be made at evaluation but those inputs must not be fed
    to new-skill optimizer updates. A separate raw provenance audit is needed
    before any future training is allowed.
    """
    pretraining_examples: int
    pretraining_steps: int
    adaptation_examples: int
    adaptation_steps: int
    screening_predictions: int
    evaluation_predictions: int
    trainable_parameters_touched: int

    def __post_init__(self):
        for key, val in asdict(self).items():
            if type(val) is not int or val < 0:
                raise ValueError(f"INVALID_COST_{key}")

    def totals(self) -> dict:
        return {
            "cumulative_optimizer_examples": self.pretraining_examples + self.adaptation_examples,
            "cumulative_optimizer_steps": self.pretraining_steps + self.adaptation_steps,
            "non_optimizer_predictions": self.screening_predictions + self.evaluation_predictions,
            "trainable_parameters_touched": self.trainable_parameters_touched,
            "pretraining_is_counted": True,
        }


def study_receipt() -> dict:
    """Minimal reproducibility facts; do not print terminal test cases."""
    proposal = TrialProposal()
    xs = train_keys()
    partition = split()
    if set(partition.train) & set(partition.selection) or set(partition.train) & set(partition.public_reserved):
        raise AssertionError("NONDISJOINT_LAW_FAMILIES")
    if set(TRAIN_GEOMETRIES) & {"h0", "h1"}:
        raise AssertionError("NOVEL_LAYOUT_SEEN_IN_TRAINING")
    if not {"g0", "g1"}.issubset(SELECTION_GEOMETRIES):
        raise AssertionError("KNOWN_LAYOUT_NOT_EVALUATED")
    # Do not use the public_reserved keys for experimental evaluation.
    sha = sha256(SOURCE.read_bytes()).hexdigest()
    serial_keys = "|".join(
        f"{k.u},{k.v},{k.c},{k.geometry},{k.demonstrations}" for k in xs)
    receipt = {
        "study": STUDY,
        "stage": proposal.stage,
        "status": "PRE_REGISTRATION_PROPOSAL_NO_OPTIMIZER",
        "source_sha256": sha,
        "train_key_order_sha256": sha256(serial_keys.encode()).hexdigest(),
        "train_pair_count": len(partition.train),
        "dev_pair_count": len(partition.selection),
        "public_reserved_pair_count_only": len(partition.public_reserved),
        "sealed_test_exists": False,
        "model_initialization_executed": False,
        "optimizer_steps_executed": 0,
        "training_authorized": False,
        "random_seed_ids_exploratory_only": list(SEEDS),
        "development_strata": {"familiar_layouts": ["g0", "g1"],
                                "novel_layouts": ["h0", "h1"]},
        "arm_names_proposed": list(ARM_NAMES),
        "costs": proposed_costs(proposal),
        "next_stage_continual_learning_approved": False,
    }
    return receipt


def start_training(*_args, **_kwargs):
    """No caller flags or environment variables can turn a proposal into consent."""
    raise PermissionError("OWNER_APPROVAL_AND_SEPARATE_STUDY_PROTOCOL_REQUIRED")


if __name__ == "__main__":
    print(json.dumps(study_receipt(), sort_keys=True, indent=2))

@dataclass(frozen=True)
class DevelopmentPrediction:
    """Prediction-only row; law metadata is used solely for scoring audits.

    Construct after a separately authorized read-only development inference;
    never hand the row's hidden coefficients to a neural forward call.
    """
    u: int
    v: int
    c: int
    geometry: str
    demonstrations: int
    predicted_symbol: int


def score_development_predictions(rows: tuple[DevelopmentPrediction, ...]) -> dict:
    """Development-only evaluation. No reserved/terminal case access.

    Must receive *every* selection law x offset x layout x count exactly once;
    neither a partial easy subset nor a duplicated good case can silently
    inflate reported accuracy. Return separate known/novel layout strata.
    """
    if not isinstance(rows, tuple):
        raise TypeError("TUPLE_OF_DEVELOPMENT_PREDICTIONS_REQUIRED")
    required = len(split().selection) * 12 * len(SELECTION_GEOMETRIES) * len(DEMONSTRATION_COUNTS)
    if len(rows) != required:
        raise AssertionError("INCOMPLETE_OR_EXCESS_DEVELOPMENT_GRID")
    allowed = set(split().selection)
    counts = {"known_layout": [0, 0], "new_layout": [0, 0],
              "three_demos": [0, 0], "six_demos": [0, 0]}
    per_layout = {geometry: [0, 0] for geometry in SELECTION_GEOMETRIES}
    seen = set()
    for row in rows:
        if not isinstance(row, DevelopmentPrediction):
            raise TypeError("UNTRUSTED_DEVELOPMENT_ROW")
        if (row.u, row.v) not in allowed:
            raise PermissionError("TRAIN_OR_RESERVED_LAW_IN_DEV_SCORE")
        if type(row.c) is not int or row.c not in range(12):
            raise ValueError("INVALID_DEV_CONSTANT")
        if row.geometry not in SELECTION_GEOMETRIES or row.demonstrations not in DEMONSTRATION_COUNTS:
            raise ValueError("INVALID_DEV_GEOMETRY_OR_COUNT")
        if type(row.predicted_symbol) is not int or not 0 <= row.predicted_symbol < 12:
            raise ValueError("INVALID_PREDICTION")
        key = (row.u, row.v, row.c, row.geometry, row.demonstrations)
        if key in seen:
            raise AssertionError("DUPLICATED_DEV_CASE")
        seen.add(key)
        canonical = make_case("selection", (row.u, row.v, row.c), row.geometry,
                              row.demonstrations)
        correct = int(row.predicted_symbol == canonical.answer)
        layout_group = "known_layout" if row.geometry in ("g0", "g1") else "new_layout"
        demos_group = "three_demos" if row.demonstrations == 3 else "six_demos"
        for group in (layout_group, demos_group):
            counts[group][0] += correct
            counts[group][1] += 1
        per_layout[row.geometry][0] += correct
        per_layout[row.geometry][1] += 1
    if len(seen) != required:
        raise AssertionError("INCOMPLETE_DEVELOPMENT_KEY_SET")
    if (counts["known_layout"][1] != 768 or counts["new_layout"][1] != 768
            or any(x[1] != 384 for x in per_layout.values())):
        raise AssertionError("INCORRECT_DEV_STRATUM_SUPPORT")
    to_report = lambda x: {"correct": x[0], "n": x[1],
                           "accuracy": x[0] / x[1]}
    return {
        "status": "DEVELOPMENT_ONLY_NOT_CONFIRMATORY",
        "source": STUDY,
        "never_used_public_reserved": True,
        "optimizer_steps_executed_by_this_function": 0,
        "by_stratum": {name: to_report(stat) for name, stat in counts.items()},
        "by_geometry": {name: to_report(stat) for name, stat in per_layout.items()},
        "total": to_report([counts["known_layout"][0] + counts["new_layout"][0], required]),
        "global_mastery_certified": False,
    }
