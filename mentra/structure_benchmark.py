"""V0.11b: one-time, preregistered audit of previously unseen two-event formats.

No optimizer or checkpoint output exists in this module. A protocol file with
explicit test families is frozen before model evaluation. Validation scores are
used only to rank already-selected research candidates; final scores are read
once after ranking. Never reuse either split to tune a future training method.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

import torch

from .compositional_curriculum import fresh_lexicons, load_model
from .contrastive_curriculum import fresh_vocab_10
from .copy_curriculum import ALPHABET, make_splits as copy_splits
from .order_curriculum import NEW_SKILLS, QUESTIONS, evaluate, aggregate, fresh_vocab as v09_vocab
from .qa_data import QAExample
from .span_curriculum import _unique_words
from .syntax_curriculum import unique_lexicons
from .tokenizer import ByteTokenizer
from .workflow import digest

PROTOCOL_VERSION = "mentra-v0.11b-frozen-format-audit-v1"
SEEDS = (1112, 1113)
# Distinct from exact formats used in V0.9 and V0.10. Each stage samples equal
# numbers of sentences for four meaningful, prespecified structure families.
FAMILIES = {
    "labeled": {
        "val": "Step A {a1} {b1}; step B {a2} {b2}.",
        "test": "Case I {a1} {b1}; case II {a2} {b2}.",
    },
    "connective": {
        "val": "{a1} {b1}, next {a2} {b2}.",
        "test": "{a1} {b1}, afterward {a2} {b2}.",
    },
    "compact": {
        "val": "{a1}-{b1} then {a2}-{b2}.",
        "test": "[{a1} {b1}] > [{a2} {b2}].",
    },
    "temporal": {
        "val": "Early {a1} {b1}; late {a2} {b2}.",
        "test": "Day {a1} {b1}; night {a2} {b2}.",
    },
}
# Explicit gates are *readiness* flags, NOT a promotion authorization. Retention
# and broader testing would still be required before any model promotion.
FAMILY_FLOOR = 0.25
OVERALL_FLOOR = 0.50
ROLE_FLOOR = 0.60


def hash_json(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fresh_lexicons_11(n_pairs: int = 24) -> dict:
    """Globally exclude *all* earlier known lexeme pools and separate 1112/1113."""
    if n_pairs < 3 or n_pairs > 48:
        raise ValueError("pairs must be in [3, 48]")
    reserved = {r.text for group in copy_splits().values() for r in group}
    reserved.update(_unique_words(606, 580, 202605))
    for split in unique_lexicons(707).values():
        reserved.update(split["actors"] + split["actions"])
    for seed in (808, 809):
        for split in fresh_lexicons(seed).values():
            reserved.update(split["actors"] + split["actions"])
    for seed in (909, 910, 911):
        for split in v09_vocab(seed).values():
            reserved.update(split["actors"] + split["actions"])
    for seed in (1010, 1011, 1012, 1013):
        for split in fresh_vocab_10(seed).values():
            reserved.update(split["actors"] + split["actions"])
    pool = ["".join(chars) for n in (3, 4) for chars in itertools.product(ALPHABET, repeat=n)]
    pool = [word for word in pool if word not in reserved]
    random.Random(110011).shuffle(pool)
    per_run = 4 * n_pairs  # val actor/action, test actor/action
    if len(pool) < len(SEEDS) * per_run:
        raise ValueError("insufficient new lexemes after historical exclusions")
    out = {}
    for i, seed in enumerate(SEEDS):
        selected = pool[i * per_run:(i + 1) * per_run]
        out[seed] = {
            "val": {"actors": tuple(selected[:n_pairs]), "actions": tuple(selected[n_pairs:2*n_pairs])},
            "test": {"actors": tuple(selected[2*n_pairs:3*n_pairs]),
                     "actions": tuple(selected[3*n_pairs:4*n_pairs])},
        }
    return out


def build_cases(words: dict, seed: int, stage: str, n_pairs: int) -> dict:
    """Every two-event pair has both orders and *all four* question labels."""
    if stage not in ("val", "test"):
        raise ValueError("not a benchmark split")
    actors = list(words["actors"])
    actions = list(words["actions"])
    if len(actors) != n_pairs or len(actions) != n_pairs:
        raise ValueError("unexpected lexicon size")
    rng = random.Random(seed + (5 if stage == "val" else 7))
    rng.shuffle(actors)
    rng.shuffle(actions)
    rows = {}
    for family, versions in FAMILIES.items():
        fmt = versions[stage]
        cases = {skill: [] for skill in NEW_SKILLS}
        for i in range(n_pairs):
            first = (actors[i], actors[(i + 1) % n_pairs],
                     actions[i], actions[(i + 1) % n_pairs])
            swapped = (first[1], first[0], first[3], first[2])
            for a1, a2, b1, b2 in (first, swapped):
                assert a1 != a2 and b1 != b2
                sentence = fmt.format(a1=a1, a2=a2, b1=b1, b2=b2)
                answers = {"first_who": a1, "last_who": a2,
                           "first_action": b1, "last_action": b2}
                for skill in NEW_SKILLS:
                    sample = QAExample(sentence + "\n" + QUESTIONS[skill],
                                       answers[skill], skill, sentence)
                    if len((sample.prompt + sample.answer + "\n").encode("utf-8")) > 65:
                        raise ValueError("64-byte context overflow")
                    cases[skill].append(sample)
        rows[family] = cases
    return rows


def protocol(n_pairs: int = 24) -> dict:
    words = fresh_lexicons_11(n_pairs)
    templates = [v[stage] for v in FAMILIES.values() for stage in ("val", "test")]
    assert len(set(templates)) == len(templates)
    result = {
        "version": PROTOCOL_VERSION,
        "seeds": SEEDS,
        "pairs_per_seed": n_pairs,
        "questions": QUESTIONS,
        "families": FAMILIES,
        "readiness_gates": {"min_family_complete": FAMILY_FLOOR,
                            "overall_complete": OVERALL_FLOOR,
                            "min_role_accuracy": ROLE_FLOOR},
        "lexicon_sha256": {
            str(seed): {stage: hashlib.sha256("\n".join(d["actors"]+d["actions"]).encode()).hexdigest()
                        for stage, d in parts.items()} for seed, parts in words.items()},
        "sample_unit": "distinct two-event sentences, including swapped orders",
        "statistical_warning": "Correlated pairs, repeated family formats and only two source seeds",
        "is_new_training_allowed": False,
        "final_examples_for_checkpoint_selection": False,
    }
    result["protocol_sha256"] = hash_json(result)
    return result


def verify_protocol(payload: dict) -> None:
    expected = protocol(payload.get("pairs_per_seed", 0))
    if hash_json(payload) != hash_json(expected):
        raise ValueError("Protocol differs from the frozen, reproducible specification")
    if payload.get("protocol_sha256") != hash_json({k:v for k,v in payload.items() if k != "protocol_sha256"}):
        raise ValueError("Protocol digest mismatch")


def flatten(family_results: dict) -> dict:
    """Macro-average across balanced format families; preserve exact counts."""
    roles = {skill: {"correct": 0, "total": 0} for skill in NEW_SKILLS}
    complete = {"correct": 0, "total": 0}
    for score in family_results.values():
        for skill in NEW_SKILLS:
            for k in ("correct", "total"):
                roles[skill][k] += score[skill][k]
        for k in ("correct", "total"):
            complete[k] += score["complete_sentences"][k]
    for row in [complete, *roles.values()]:
        row["accuracy"] = round(row["correct"] / row["total"], 6)
    return {"complete_sentences": complete,
            "question_total": {"correct": sum(roles[s]["correct"] for s in NEW_SKILLS),
                               "total": sum(roles[s]["total"] for s in NEW_SKILLS)},
            "roles": roles,
            "worst_family_complete": min(score["complete_sentences"]["accuracy"]
                                         for score in family_results.values())}


def rank(aggregate_scores: dict) -> tuple:
    """Worst format family first; total 4/4 second, weakest role third."""
    return (aggregate_scores["worst_family_complete"],
            aggregate_scores["complete_sentences"]["accuracy"],
            min(aggregate_scores["roles"][s]["accuracy"] for s in NEW_SKILLS))


def readiness(aggregate_scores: dict) -> bool:
    return (aggregate_scores["worst_family_complete"] >= FAMILY_FLOOR
            and aggregate_scores["complete_sentences"]["accuracy"] >= OVERALL_FLOOR
            and min(aggregate_scores["roles"][s]["accuracy"] for s in NEW_SKILLS) >= ROLE_FLOOR)


def score_stage(model, data: dict, stage: str, token: ByteTokenizer, n_pairs: int) -> dict:
    cases = build_cases(data[stage], data["seed"], stage, n_pairs)
    scores = {family: evaluate(model, questions, token) for family, questions in cases.items()}
    return {"families": scores, "aggregate": flatten(scores)}


def run(frozen: dict, checkpoints: dict, out: Path) -> dict:
    if out.exists():
        raise FileExistsError("Refusing to overwrite prior benchmark report")
    verify_protocol(frozen)
    torch.set_num_threads(2)
    vocab = fresh_lexicons_11(frozen["pairs_per_seed"])
    token = ByteTokenizer()
    results = {}
    initial_sha = {}
    for seed in SEEDS:
        sources = checkpoints[seed]
        if set(sources) != {"ordinary", "contrastive"}:
            raise ValueError("Must evaluate both V0.10 arms for every source seed")
        models = {}
        results[str(seed)] = {}
        initial_sha[str(seed)] = {}
        for arm, path in sources.items():
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            initial_sha[str(seed)][arm] = digest(Path(path))
            models[arm] = load_model(str(path), "cpu")
            # No final-test read in the validation/ranking loop.
            results[str(seed)][arm] = {"validation": score_stage(models[arm],
                {**vocab[seed], "seed": seed}, "val", token, frozen["pairs_per_seed"])}
        selected = max(sorted(sources), key=lambda arm: rank(results[str(seed)][arm]["validation"]["aggregate"]))
        results[str(seed)]["validation_preferred_arm"] = selected
        for arm, model in models.items():
            results[str(seed)][arm]["final_test"] = score_stage(model,
                {**vocab[seed], "seed": seed}, "test", token, frozen["pairs_per_seed"])
            results[str(seed)][arm]["readiness_flag"] = readiness(
                results[str(seed)][arm]["final_test"]["aggregate"])
    # Checkpoint bytes are never modified by this audit.
    for seed in SEEDS:
        for arm, path in checkpoints[seed].items():
            if digest(Path(path)) != initial_sha[str(seed)][arm]:
                raise RuntimeError("Source checkpoint changed during audit")
    report = {"study": PROTOCOL_VERSION, "protocol_sha256": frozen["protocol_sha256"],
              "sources": initial_sha, "results": results,
              "status": "post-selection audit; no training or model promotion",
              "limitations": ["Synthetic 3–4 character words drawn from a nine-character alphabet",
                              "Fresh benchmark is now exposed after evaluation and must not be reused for tuning",
                              "Repeated lexical pairs across families and counterfactual orderings",
                              "Two source seeds do not establish statistical significance",
                              "Readiness flags do not test old-skill retention"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", help="Write protocol JSON before any evaluation")
    parser.add_argument("--protocol", help="Previously frozen protocol JSON")
    parser.add_argument("--report", default="reports/format_audit_v0.11b.json")
    parser.add_argument("--seed1012-ordinary", default="checkpoints/seed1012/mentra-v0.10-ordinary.pt")
    parser.add_argument("--seed1012-contrastive", default="checkpoints/seed1012/mentra-v0.10-contrastive.pt")
    parser.add_argument("--seed1013-ordinary", default="checkpoints/seed1013/mentra-v0.10-ordinary.pt")
    parser.add_argument("--seed1013-contrastive", default="checkpoints/seed1013/mentra-v0.10-contrastive.pt")
    args = parser.parse_args()
    if args.freeze:
        p=Path(args.freeze)
        if p.exists():
            raise FileExistsError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(protocol(), indent=2) + "\n", encoding="utf-8")
        print("FROZEN PROTOCOL",p,"SHA256",protocol()["protocol_sha256"])
        return
    if not args.protocol:
        parser.error("Run --freeze first, then provide --protocol")
    checkpoints = {seed: {arm: getattr(args, f"seed{seed}_{arm}")
                          for arm in ("ordinary", "contrastive")} for seed in (1012, 1013)}
    # Data-generation seeds 1112/1113 are independent from source checkpoint seeds.
    sources = {1112:checkpoints[1012],1113:checkpoints[1013]}
    results = run(json.loads(Path(args.protocol).read_text(encoding="utf-8")), sources,
                  Path(args.report))
    for seed in SEEDS:
        entry=results["results"][str(seed)]
        print(seed, "selected from val:",entry["validation_preferred_arm"])
        for arm in ("ordinary", "contrastive"):
            print(arm, "validation",entry[arm]["validation"]["aggregate"],
                  "test",entry[arm]["final_test"]["aggregate"],flush=True)


if __name__ == "__main__":
    main()
