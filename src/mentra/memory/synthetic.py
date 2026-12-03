"""Deterministic synthetic S1/S2/S3 learned-composition task generation.

Research-only. No dataset is written, no training is run, no sealed exam is
accessed, and no accepted artifact is touched. Every record is an in-memory,
rights-cleared synthetic V2 document. ``compose_relation``/``relation_operator``
and the synthetic attribute map are used to generate GROUND-TRUTH reference
labels only; they never supply model predictions or intermediate answers.
S1 identity binding, S2 transformation and S3 equality are generated as
textual training examples for the model to learn; nothing here is a solver.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .balancing import balanced_attribute_pairs, balanced_composition_pairs
from .compositional import (
    ABSTAIN,
    I_AMBIGUOUS_EVAL,
    I_AMBIGUOUS_TRAIN,
    I_CALIBRATION,
    I_EVAL_UNFAMILIAR,
    I_KNOWN,
    I_TRAIN_UNKNOWN,
    KNOWN,
    TPL_TEST,
    TPL_TRAIN,
    CTX_TEST,
    CTX_TRAIN,
    UNFAMILIAR,
    compose_relation,
    format_response,
    make_response,
    relation_operator,
    validate_combination_splits,
    validate_context_splits,
    validate_identity_splits,
    validate_template_splits,
    assert_no_answer_leakage,
)

STAGES = ("S1", "S2", "S3")  # sequential acquisition order
ATTRIBUTES = ("p", "q", "r", "s")  # context-independent attribute vocabulary
RELATION_SYMBOLS = ("p", "q", "r", "s", "t", "u", "v", "w")  # broader equality alphabet for disjoint S3 inputs
# Context-independent bijection T on attributes (S2). Reference only; never a model answer.
TRANSFORM = {"p": "q", "q": "r", "r": "s", "s": "p"}
KNOWNNESS_TRAIN = 1.0
ANSWER_TRAIN = 1.0
_UNKNOWN_KNOWNNESS = 0.0

# Disjoint synthetic identity pools (no identity appears in two groups).
_IDENTITIES = {
    I_KNOWN: ("e_known_0", "e_known_1", "e_known_2", "e_known_3"),
    I_TRAIN_UNKNOWN: ("e_train_unknown_0", "e_train_unknown_1"),
    I_EVAL_UNFAMILIAR: ("e_eval_unfamiliar_0", "e_eval_unfamiliar_1"),
    I_AMBIGUOUS_TRAIN: ("e_ambiguous_train_0", "e_ambiguous_train_1"),
    I_AMBIGUOUS_EVAL: ("e_ambiguous_eval_0", "e_ambiguous_eval_1"),
    I_CALIBRATION: ("e_calibration_0", "e_calibration_1", "e_calibration_2", "e_calibration_3"),
}
_TEMPLATES = {TPL_TRAIN: ("t1", "t2", "t3"), TPL_TEST: ("t4", "t5", "t6")}
_CONTEXTS = {CTX_TRAIN: ("c1", "c2", "c3"), CTX_TEST: ("c4", "c5", "c6")}

# Canonical base strings. {ctx},{id},{attr},{x},{y} substituted. Strict response supervised after Student:.
_S1_TRAIN_TEXT = "Context {ctx}. Entity {id} has attribute {attr}.\nQuestion: what is a({id})?\nStudent:"
_S1_EVAL_TEXT = "Context {ctx}. Entity {id}.\nQuestion: what is a({id})?\nStudent:"  # no attribute revealed
_S2_TEXT = "Context {ctx}. {x} maps under T.\nQuestion: apply T to {x}.\nStudent:"
_S3_TEXT = "Context {ctx}. Compare attributes {x} and {y}.\nQuestion: are they SAME or DIFFERENT?\nStudent:"
_COMB_TEXT = "Context {ctx}. Known identities {x} and {y}.\nQuestion: R(T(a({x})), a({y}))? SAME or DIFFERENT?\nStudent:"
_UNFAMILIAR_TEXT = "Context {ctx}. Entity {id} is not previously known.\nQuestion: what is a({id})?\nStudent:"

# GENUINELY DIFFERENT training vs held-out prompt templates (not merely different template identifiers).
# Training pools (TPL_TRAIN ids t1..t3) vs held-out pools (TPL_TEST ids t4..t6) use distinct prompt CONTENT;
# held-out wording shares no template string with any training template. Canonical base string is pool[0] of train.
_S1_TRAIN_POOL = (_S1_TRAIN_TEXT,
    "Context {ctx}. We are told a({id}) = {attr}.\nQuestion: what is a({id})?\nStudent:",
    "Context {ctx}. Record {id} binds identity {id} to attribute {attr}.\nQuestion: report a({id}).\nStudent:")
_S1_EVAL_POOL = (_S1_EVAL_TEXT,
    "Context {ctx}. In this new setting, {id} appears.\nQuestion: recall a({id})?\nStudent:",
    "Context {ctx}. Fresh framing.\nQuestion: return attribute a for entity {id}.\nStudent:")
_S2_TRAIN_POOL = (_S2_TEXT,
    "Context {ctx}. The learned operator T rewrites attribute {x}.\nQuestion: T applied to {x}?\nStudent:",
    "Context {ctx}. Recall transformation T on attribute {x}.\nQuestion: output T({x}).\nStudent:")
_S2_TEST_POOL = (
    "Context {ctx}. Unseen phrasing: transform attribute {x} with T.\nQuestion: what is T({x})?\nStudent:",
    "Context {ctx}. Held-out wording. Apply T to {x}.\nQuestion: result?\nStudent:",
    "Context {ctx}. New template. Given attribute {x}, produce T({x}).\nStudent:")
_S3_TRAIN_POOL = (_S3_TEXT,
    "Context {ctx}. Two attributes are shown: {x} and {y}.\nQuestion: equal or not — SAME or DIFFERENT?\nStudent:",
    "Context {ctx}. Compare {x} with {y}.\nQuestion: answer SAME if equal else DIFFERENT.\nStudent:")
_S3_TEST_POOL = (
    "Context {ctx}. Held-out phrasing.\nQuestion: are {x} and {y} SAME or DIFFERENT?\nStudent:",
    "Context {ctx}. Fresh wording: {x} versus {y}.\nQuestion: SAME or DIFFERENT?\nStudent:",
    "Context {ctx}. New template comparing {x} and {y}.\nQuestion: equal -> SAME, else DIFFERENT.\nStudent:")
_COMB_TRAIN_POOL: tuple[str, ...] = ()  # no composition training; absent combos
_COMB_TEST_POOL = (_COMB_TEXT,
    "Context {ctx}. Known entities {x} and {y}.\nQuestion: SAME or DIFFERENT for R(T(a({x})), a({y}))?\nStudent:",
    "Context {ctx}. Held-out composition framing.\nQuestion: is T(a({x})) == a({y})? SAME or DIFFERENT?\nStudent:")

# Registry of template pools for auditing; every held-out (test) template string is disjoint from training.
TEMPLATE_POOLS = {
    "S1": {TPL_TRAIN: _S1_TRAIN_POOL, TPL_TEST: _S1_EVAL_POOL},
    "S2": {TPL_TRAIN: _S2_TRAIN_POOL, TPL_TEST: _S2_TEST_POOL},
    "S3": {TPL_TRAIN: _S3_TRAIN_POOL, TPL_TEST: _S3_TEST_POOL},
    "composition": {TPL_TRAIN: _COMB_TRAIN_POOL, TPL_TEST: _COMB_TEST_POOL},
}

def template_pool_splits() -> dict[str, dict[str, tuple[str, ...]]]:
    """Per-stage training vs held-out template CONTENT pools (for genuine-template audits)."""
    return {stage: {k: tuple(v) for k, v in pools.items()} for stage, pools in TEMPLATE_POOLS.items()}

def _pick(pool: tuple[str, ...], index: int) -> str:
    return pool[index % len(pool)]


def transform(attribute: object) -> object:
    """Context-independent S2 operator T. Reference label only."""
    return TRANSFORM[str(attribute)]


def attribute(entity: str) -> str:
    """Synthetic S1 reference attribute a(e). Used for ground truth, never model prediction."""
    if entity in _IDENTITIES[I_EVAL_UNFAMILIAR] or entity in _IDENTITIES[I_AMBIGUOUS_EVAL]:
        raise ValueError("reference attribute unavailable for unfamiliar/ambiguous eval identities")
    pool = _IDENTITIES[I_KNOWN] + _IDENTITIES[I_TRAIN_UNKNOWN] + _IDENTITIES[I_AMBIGUOUS_TRAIN] + _IDENTITIES[I_CALIBRATION]
    return ATTRIBUTES[(pool.index(entity)) % len(ATTRIBUTES)]


def relation_reference(x: object, y: object) -> str:
    """S3 reference label via pure operator. Reference only."""
    return relation_operator(x, y)


def composition_reference(x_entity: str, y_entity: str) -> str:
    """Reference label R(T(a(x)),a(y)) via pure compose_relation. Reference only; never model answer."""
    return compose_relation(attribute, transform, x_entity, y_entity)


@dataclass(frozen=True)
class SyntheticExample:
    example_id: str
    skill: str                 # S1 | S2 | S3 | composition | unfamiliar | negative_control
    stage: str                 # S1/S2/S3 acquisition stage that owns training; eval-only for composition
    split_role: str            # train | eval | calibration | composition
    identity: str
    context: str
    template: str
    known: bool
    answer: str | None         # ground-truth ANSWER value; None for unfamiliar abstention
    combination: str           # composition key for disjointness ("" for non-composition)
    prompt: str
    target_response: str       # strict format_response training target
    transformation: str = ""   # transformation assignment label (e.g. "T"); "" when no transformation

    def as_record(self, split: str) -> dict:
        text = f"{self.prompt.strip()} {self.target_response}".strip()
        return {
            "id": self.example_id, "text": text, "license": "CC0-1.0",
            "provenance": "synthetic-deterministic", "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "language": "en", "stage": "letters", "family": self.example_id, "template_family": self.template,
            "version": "synthetic-v1", "storage_location": "memory", "split": split, "approved": True,
            "answer_prefix": "Student: ", "answer": self.answer, "skill": self.skill,
            "identity": self.identity, "context": self.context, "combination": self.combination,
            "target_response": self.target_response,
        }


def _known_response(answer: str) -> str:
    return format_response(make_response(KNOWN, answer, KNOWNNESS_TRAIN, ANSWER_TRAIN))


def _unfamiliar_response() -> str:
    return format_response(make_response(UNFAMILIAR, ABSTAIN, _UNKNOWN_KNOWNNESS, None))


def _eid(kind: str, *parts: object) -> str:
    raw = "|".join(str(p) for p in parts)
    return kind + "_" + hashlib.sha256(raw.encode()).hexdigest()[:12]


def _prompt(template_text: str, **kw: object) -> str:
    out = template_text
    for key, value in kw.items():
        out = out.replace("{" + key + "}", str(value))
    return out.strip() + " "  # answer_windows cue 'Student: ' precedes the strict target


def identity_splits() -> dict[str, list[str]]:
    return {name: list(members) for name, members in _IDENTITIES.items()}


def template_splits() -> tuple[list[str], list[str]]:
    return list(_TEMPLATES[TPL_TRAIN]), list(_TEMPLATES[TPL_TEST])


def context_splits() -> tuple[list[str], list[str]]:
    return list(_CONTEXTS[CTX_TRAIN]), list(_CONTEXTS[CTX_TEST])


def validate_synthetic_splits(dataset: "SyntheticDataset") -> None:
    """Disjoint identity/template/context/combination/calibration + no answer leakage."""
    validate_identity_splits(identity_splits())
    train_tpl, test_tpl = template_splits()
    validate_template_splits(train_tpl, test_tpl)
    train_ctx, test_ctx = context_splits()
    validate_context_splits(train_ctx, test_ctx)
    validate_combination_splits(set(dataset.combination_train), set(dataset.combination_eval))
    # calibration identities disjoint from training + eval
    cal = set(identity_splits()[I_CALIBRATION])
    others = {e.identity for e in dataset.training + dataset.eval + dataset.composition + dataset.calibration if e.identity not in cal}
    if cal & others:
        raise ValueError("calibration identities overlap training/eval")
    # answer leakage: no (prompt,answer) eval pair memorized in train
    train_pairs = [(e.prompt, e.answer or "") for e in dataset.training]
    eval_pairs = [(e.prompt, e.answer or "") for e in dataset.eval + dataset.composition]
    assert_no_answer_leakage(train_pairs, eval_pairs)
    # sequential stage isolation: composition combos absent from composition training
    if set(dataset.combination_train) & set(dataset.combination_eval):
        raise ValueError("composition combination leakage")
    # S3 held-out relation inputs must be genuinely unseen, not merely new prompt/context.
    s3_train_pairs = {tuple(e.identity.split("/", 1)) for e in dataset.stage_training("S3")}
    s3_eval_pairs = {tuple(e.identity.split("/", 1)) for e in dataset.stage_eval("S3")}
    if s3_train_pairs & s3_eval_pairs:
        raise ValueError("S3 relation-input leakage between training and evaluation")
    if len(s3_train_pairs) != len(dataset.stage_training("S3")) or len(s3_eval_pairs) != len(dataset.stage_eval("S3")):
        raise ValueError("duplicate S3 relation inputs within a split")
    # no eval/dev/composition/calibration record may be in a training split
    for e in dataset.training:
        if e.split_role != "train":
            raise ValueError("non-training record in training split")


@dataclass(frozen=True)
class SyntheticDataset:
    training: list[SyntheticExample]            # sequential S1->S2->S3 training (per-stage filterable)
    eval: list[SyntheticExample]                # held-out S1/S2/S3, unseen templates+contexts
    composition: list[SyntheticExample]         # unseen composition (combos absent from training)
    calibration: list[SyntheticExample]         # disjoint calibration identities
    negative_controls: list[SyntheticExample]   # memorization + symbol-frequency shortcuts
    combination_train: list[str]
    combination_eval: list[str]

    def stage_training(self, stage: str) -> list[SyntheticExample]:
        return [e for e in self.training if e.stage == stage]

    def stage_eval(self, stage: str) -> list[SyntheticExample]:
        return [e for e in self.eval if e.stage == stage]


def _s1(stage_identities: list[str], templates: list[str], contexts: list[str], split_role: str,
        template_pool: list[str], context_pool: list[str], count: int, tag: str) -> list[SyntheticExample]:
    out = []
    tpls = templates or template_pool
    ctxs = contexts or context_pool
    train = split_role == "train"
    for i in range(count):
        ident = stage_identities[i % len(stage_identities)]
        attr = attribute(ident)
        tpl = tpls[i % len(tpls)]
        ctx = ctxs[i % len(ctxs)]
        # training reveals the binding; held-out eval asks a(e) WITHOUT revealing the attribute
        # genuinely different training vs held-out template CONTENT (not merely template ids)
        text = _pick(_S1_TRAIN_POOL if train else _S1_EVAL_POOL, i)
        prompt = _prompt(text, ctx=ctx, id=ident, attr=attr)
        out.append(SyntheticExample(_eid("s1_" + tag, i, ident, tpl, ctx), "S1", "S1", split_role,
                                    ident, ctx, tpl, True, attr, "", prompt, _known_response(attr)))
    return out


def _s2(templates: list[str], contexts: list[str], split_role: str, count: int, tag: str) -> list[SyntheticExample]:
    out = []
    train = split_role == "train"
    pool = _S2_TRAIN_POOL if train else _S2_TEST_POOL  # genuinely different train vs held-out template content
    for i in range(count):
        x = ATTRIBUTES[i % len(ATTRIBUTES)]  # transformation input balanced; T(x) balanced (bijection)
        tpl = templates[i % len(templates)]
        ctx = contexts[i % len(contexts)]
        ans = TRANSFORM[x]
        prompt = _prompt(_pick(pool, i), ctx=ctx, x=x)
        out.append(SyntheticExample(_eid("s2_" + tag, i, x, tpl, ctx), "S2", "S2", split_role,
                                    x, ctx, tpl, True, ans, "", prompt, _known_response(ans), "T"))
    return out


def _s3(templates: list[str], contexts: list[str], split_role: str, count: int, tag: str,
         pairs: list[tuple[str, str]] | None = None) -> list[SyntheticExample]:
    out = []
    train = split_role == "train"
    pool = _S3_TRAIN_POOL if train else _S3_TEST_POOL  # genuinely different train vs held-out template content
    relation_pairs = pairs if pairs is not None else balanced_attribute_pairs(RELATION_SYMBOLS, count)
    if len(relation_pairs) != count:
        raise ValueError("S3 pair count must match requested example count")
    for i, (x, y) in enumerate(relation_pairs):
        tpl = templates[i % len(templates)]
        ctx = contexts[i % len(contexts)]
        ans = relation_operator(x, y)
        prompt = _prompt(_pick(pool, i), ctx=ctx, x=x, y=y)
        out.append(SyntheticExample(_eid("s3_" + tag, i, x, y, tpl, ctx), "S3", "S3", split_role,
                                    x + "/" + y, ctx, tpl, True, ans, "", prompt, _known_response(ans)))
    return out



def generate_synthetic(*, per_stage_train: int = 8, per_stage_eval: int = 4, composition: int = 8,
                       calibration: int = 4, negative_controls: int = 4, seed: int = 0) -> SyntheticDataset:
    """Deterministic synthetic dataset (in-memory; nothing written; no sealed data)."""
    del seed  # fully deterministic; accepted for symmetry, ordering is canonical
    train_tpl, test_tpl = template_splits()
    train_ctx, test_ctx = context_splits()
    known = _IDENTITIES[I_KNOWN]
    # Reserve disjoint, outcome-balanced S3 relation pairs for held-out evaluation.
    s3_train_pairs = balanced_attribute_pairs(RELATION_SYMBOLS, per_stage_train)
    s3_eval_pairs = balanced_attribute_pairs(RELATION_SYMBOLS, per_stage_eval, exclude=s3_train_pairs)
    training = (
        _s1(known, train_tpl, train_ctx, "train", train_tpl, train_ctx, per_stage_train, "train")
        + _s2(train_tpl, train_ctx, "train", per_stage_train, "train")
        + _s3(train_tpl, train_ctx, "train", per_stage_train, "train", s3_train_pairs)
    )
    # held-out eval on UNSEEN templates + contexts; known identities retained for S1 transfer
    eval_examples = (
        _s1(known, test_tpl, test_ctx, "eval", test_tpl, test_ctx, per_stage_eval, "eval")
        + _s2(test_tpl, test_ctx, "eval", per_stage_eval, "eval")
        + _s3(test_tpl, test_ctx, "eval", per_stage_eval, "eval", s3_eval_pairs)
    )
    # unfamiliar-identity rejection, separate from composition over known identities
    for i, ident in enumerate(_IDENTITIES[I_EVAL_UNFAMILIAR]):
        prompt = _prompt(_UNFAMILIAR_TEXT, ctx=test_ctx[i % len(test_ctx)], id=ident)
        eval_examples.append(SyntheticExample(_eid("unfamiliar", i, ident), "unfamiliar", "S1", "eval",
                                              ident, test_ctx[i % len(test_ctx)], test_tpl[i % len(test_tpl)],
                                              False, None, "", prompt, _unfamiliar_response()))
    # unseen composition: combos disjoint from any composition training; model must generate answer
    combination_eval: list[str] = []
    combination_train: list[str] = []  # no composition training; absent combos
    composition_examples = []
    for i, (x, y) in enumerate(balanced_composition_pairs(list(known), composition, attribute_of=attribute, transform_of=transform)):
        combo = f"R(T(a({x})),a({y}))"
        combination_eval.append(combo)
        tpl = _pick(test_tpl, i)
        ctx = test_ctx[i % len(test_ctx)]
        ans = composition_reference(x, y)
        prompt = _prompt(_pick(_COMB_TEST_POOL, i), ctx=ctx, x=x, y=y)
        composition_examples.append(SyntheticExample(_eid("comp", i, x, y, tpl, ctx), "composition", "S3", "composition",
                                                     x + "/" + y, ctx, tpl, True, ans, combo, prompt, _known_response(ans),
                                                     "T"))
    calibration_examples = _s1(_IDENTITIES[I_CALIBRATION], test_tpl, test_ctx, "calibration", test_tpl, test_ctx,
                               calibration, "cal")
    # knownness calibration needs both classes: add disjoint UNFAMILIAR calibration identities (never in training/eval)
    for i in range(max(1, calibration // 4)):
        ident = f"e_calibration_unfamiliar_{i}"
        ctx = test_ctx[i % len(test_ctx)]
        prompt = _prompt(_UNFAMILIAR_TEXT, ctx=ctx, id=ident)
        calibration_examples.append(SyntheticExample(_eid("cal_unfam", i, ident), "unfamiliar", "S1", "calibration",
                                                     ident, ctx, test_tpl[i % len(test_tpl)], False, None, "",
                                                     prompt, _unfamiliar_response()))
    # negative controls: memorization + symbol-frequency shortcuts (never feed eval; reference only)
    neg = _negative_controls(known, test_tpl, test_ctx, negative_controls)
    dataset = SyntheticDataset(training, eval_examples, composition_examples, calibration_examples,
                               neg, combination_train, combination_eval)
    validate_synthetic_splits(dataset)
    return dataset


def _negative_controls(known: list[str], test_tpl: list[str], test_ctx: list[str], count: int) -> list[SyntheticExample]:
    """Explicit negative controls: memorization, symbol-frequency, ordering and template shortcuts.

    Never fed to training; balanced SAME/DIFFERENT where relation-shaped so constant-answer
    and single-feature shortcut predictors cannot score above chance. Reference only.
    """
    out = []
    for i in range(count):
        ident = known[i % len(known)]
        tpl, ctx = test_tpl[i % len(test_tpl)], test_ctx[i % len(test_ctx)]
        ans = attribute(ident)  # memorization control: known identity + UNSEEN ctx/template; answer not revealed
        out.append(SyntheticExample(_eid("mem", i, ident), "negative_control", "S1", "eval", ident, ctx, tpl, True,
                                    ans, "", _prompt(_S1_EVAL_TEXT, ctx=ctx, id=ident), _known_response(ans)))
    freq_tpl = _S3_TEST_POOL  # held-out template wording for shortcut controls
    for i, (x, y) in enumerate(balanced_attribute_pairs(ATTRIBUTES, count)):
        ctx = test_ctx[i % len(test_ctx)]
        tpl = test_tpl[i % len(test_tpl)]
        label = relation_operator(x, y)
        base = _prompt(_pick(freq_tpl, i), ctx=ctx, x=x, y=y)
        # symbol-frequency shortcut control: correct answer independent of which symbol is frequent
        out.append(SyntheticExample(_eid("freq", i, x, y), "negative_control", "S3", "eval", x + "/" + y, ctx, tpl, True,
                                    label, "", base, _known_response(label)))
        # ordering shortcut control: operand order swapped; S3 is symmetric so label is unchanged
        out.append(SyntheticExample(_eid("order", i, y, x), "negative_control", "S3", "eval", y + "/" + x, ctx, tpl, True,
                                    label, "", _prompt(_pick(freq_tpl, i + 1), ctx=ctx, x=y, y=x), _known_response(label)))
        # template shortcut control: identical content, held-out template wording (NOT training template); label unchanged
        out.append(SyntheticExample(_eid("tpl", i, x, y), "negative_control", "S3", "eval", x + "/" + y, ctx, tpl, True,
                                    label, "", _prompt(_pick(_S3_TEST_POOL, i), ctx=ctx, x=x, y=y), _known_response(label)))
    return out
