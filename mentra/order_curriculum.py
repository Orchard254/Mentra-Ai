"""V0.9: train a novel two-event first/last selection rule, compare format diversity.

We teach the same four conditional output skills in two arms: one sentence
format versus three formats at equal optimizer-step and batch budgets. Every
question is grounded by two distinct actors and actions in the same input.
The source checkpoint is V0.8 research-only, never the official V0.3 model.

Validation vocabulary and sentence formats select checkpoints; only after
locking both arms is the separate final-test dataset accessed for evaluation.
This remains a small synthetic experiment, not proof of understanding time.
"""

import argparse
import copy
import hashlib
import itertools
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .compositional_curriculum import fresh_lexicons, load_model
from .copy_curriculum import ALPHABET, make_splits as copy_splits, score_copy
from .evaluate import evaluate_bytes
from .model import MentraLM
from .qa_data import QAExample, SKILLS as OLD_SKILLS, examples as old_examples
from .span_curriculum import _unique_words
from .syntax_curriculum import batched_answers, unique_lexicons as v07_lexicons
from .teach import per_skill_accuracy, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

NEW_SKILLS = ("first_who", "last_who", "first_action", "last_action")
QUESTIONS = {
    "first_who": "Who first? ",
    "last_who": "Who last? ",
    "first_action": "Action first? ",
    "last_action": "Action last? ",
}
TRAIN_FORMATS = (
    "{a1} did {b1}; {a2} did {b2}.",
    "{a1}:{b1}. Then {a2}:{b2}.",
    "One {a1} {b1}, two {a2} {b2}.",
)
VALIDATION_FORMATS = (
    "Start {a1} {b1}; end {a2} {b2}.",
    "{a1} {b1} -> {a2} {b2}.",
)
TEST_FORMATS = (
    "{a1} {b1} before {a2} {b2}.",
    "First {a1}:{b1}. Last {a2}:{b2}.",
)


def fresh_vocab(seed: int = 909, train_terms: int = 160, eval_terms: int = 24,
                copy_seed: int = 202605):
    """Exclude all generated previous vocab, including V0.8 seeds 808/809."""
    if min(train_terms, eval_terms) < 2:
        raise ValueError("Need at least two distinct terms per split")
    reserved = {e.text for rows in copy_splits(copy_seed).values() for e in rows}
    reserved.update(_unique_words(606, 580, copy_seed))
    for stage in v07_lexicons(707).values():
        reserved.update(stage["actors"] + stage["actions"])
    for s in (808, 809):
        for stage in fresh_lexicons(s, copy_seed=copy_seed).values():
            reserved.update(stage["actors"] + stage["actions"])
    pool = ["".join(chars) for n in (3, 4) for chars in itertools.product(ALPHABET, repeat=n)]
    pool = [word for word in pool if word not in reserved]
    random.Random(seed).shuffle(pool)
    required = 2 * (train_terms + 2 * eval_terms)
    if required > len(pool):
        raise ValueError("Not enough previously unseen words")
    result = {}
    offset = 0
    for split, n in (("train", train_terms), ("val", eval_terms), ("test", eval_terms)):
        result[split] = {"actors": tuple(pool[offset:offset + n]),
                         "actions": tuple(pool[offset + n:offset + 2 * n])}
        offset += 2 * n
    assert len(set(word for d in result.values() for role in d.values() for word in role)) == required
    return result


def build_dataset(seed: int = 909, train_terms: int = 160, eval_terms: int = 24,
                  train_pairs: int = 280, copy_seed: int = 202605):
    """Strictly disjoint vocabulary and sentence formats, counterfactual pairs.

    Each heldout source has two orientations (swap both event slots) and all
    four questions, making fixed-position and lexical-only answers fail.
    """
    if train_pairs < 1:
        raise ValueError("train_pairs must be positive")
    templates = {"train": TRAIN_FORMATS, "val": VALIDATION_FORMATS, "test": TEST_FORMATS}
    all_formats = [t for ts in templates.values() for t in ts]
    if len(set(all_formats)) != len(all_formats):
        raise ValueError("Leaked exact sentence structure across splits")
    words = fresh_vocab(seed, train_terms, eval_terms, copy_seed)
    sets = {}
    for stage, formats in templates.items():
        rng = random.Random(seed + {"train": 1, "val": 2, "test": 3}[stage])
        actors, actions = words[stage]["actors"], words[stage]["actions"]
        if stage == "train":
            sources = [tuple(rng.sample(actors, 2) + rng.sample(actions, 2))
                       for _ in range(train_pairs)]
        else:
            # Every role term is assessed, not just frequently sampled terms.
            shuffled_actors, shuffled_actions = list(actors), list(actions)
            rng.shuffle(shuffled_actors)
            rng.shuffle(shuffled_actions)
            sources = [(shuffled_actors[i], shuffled_actors[(i + 1) % len(actors)],
                        shuffled_actions[i], shuffled_actions[(i + 1) % len(actions)])
                       for i in range(len(actors))]
        cases = {skill: [] for skill in NEW_SKILLS}
        for a1, a2, b1, b2 in sources:
            assert a1 != a2 and b1 != b2
            # Eval explicitly checks order reversal with the *same* content.
            orderings = ((a1, a2, b1, b2), (a2, a1, b2, b1)) if stage != "train" else ((a1, a2, b1, b2),)
            for aa1, aa2, bb1, bb2 in orderings:
                for fmt in formats:
                    sentence = fmt.format(a1=aa1, a2=aa2, b1=bb1, b2=bb2)
                    labels = {"first_who": aa1, "last_who": aa2,
                              "first_action": bb1, "last_action": bb2}
                    for skill in NEW_SKILLS:
                        example = QAExample(sentence + "\n" + QUESTIONS[skill], labels[skill], skill, sentence)
                        if len((example.prompt + example.answer + "\n").encode("utf-8")) > 65:
                            raise ValueError("Exceeds the student's 64-token context")
                        cases[skill].append(example)
        sets[stage] = cases
    manifest = {
        "dataset_seed": seed,
        "templates": templates,
        "roles": ["first actor", "second actor", "first action", "second action"],
        "skills": NEW_SKILLS,
        "examples": {stage: {skill: len(rows) for skill, rows in group.items()}
                     for stage, group in sets.items()},
        "lexicon_sizes": {stage: {k: len(v) for k, v in group.items()} for stage, group in words.items()},
        "lexicon_hashes": {stage: hashlib.sha256("\n".join(v["actors"] + v["actions"]).encode()).hexdigest()
                           for stage, v in words.items()},
        "heldout_order_swaps": True,
        "excluded_earlier_vocab": "V0.5, V0.6, V0.7, and both V0.8 seed runs",
        "correctness_oracle": "Every 2-event sentence has four associated, complementary target questions",
    }
    return sets, manifest


def evaluate(model: MentraLM, examples: dict, tokenizer: ByteTokenizer):
    scores = {}
    per_sentence = {}
    for skill in NEW_SKILLS:
        pool = examples[skill]
        predicted = batched_answers(model, [e.prompt for e in pool], tokenizer, limit=9, batch_size=32)
        success = sum(p == e.answer for p, e in zip(predicted, pool))
        scores[skill] = {"correct": success, "total": len(pool),
                         "accuracy": round(success / len(pool), 6)}
        for e, p in zip(pool, predicted):
            per_sentence.setdefault(e.sentence, {})[skill] = (p == e.answer)
    all_four = sum(len(scores_for_sentence) == len(NEW_SKILLS) and all(scores_for_sentence.values())
                   for scores_for_sentence in per_sentence.values())
    scores["complete_sentences"] = {"correct": all_four, "total": len(per_sentence),
                                    "accuracy": round(all_four / len(per_sentence), 6)}
    return scores


def aggregate(scores: dict):
    values = [scores[skill] for skill in NEW_SKILLS]
    return {"correct": sum(v["correct"] for v in values),
            "total": sum(v["total"] for v in values),
            "accuracy": round(sum(v["correct"] for v in values) /
                              sum(v["total"] for v in values), 6)}


def _v08_retention_cases(seed: int):
    """Sample the V0.8 validation pool, never its final-test pool."""
    from .compositional_curriculum import make_lessons
    val = make_lessons(dataset_seed=seed, train_terms=300, eval_terms=32, train_pairs=240)[0]["val"]
    # Deterministic evenly spaced ~32 prompts per skill, including all templates.
    return {skill: [val[skill][i] for i in range(0, len(val[skill]), 11)] for skill in OLD_SKILLS}


def _v08_rehearsal_cases(seed: int):
    """Use previously trained V0.8 examples, never its validation/test data."""
    from .compositional_curriculum import make_lessons
    return make_lessons(dataset_seed=seed, train_terms=300, eval_terms=32,
                        train_pairs=240)[0]["train"]


def _retention(model, token, oldqa, copies, oldgrammar, lang_val):
    from .compositional_curriculum import exact_accuracy
    return {
        "old_qa": per_skill_accuracy(model, oldqa["val"], token),
        "copy": score_copy(model, copies["val"], token)["accuracy"],
        "v08_grammar": exact_accuracy(model, oldgrammar, token),
        "language_loss": evaluate_bytes(model, lang_val, windows=16)["loss"],
    }


def acceptable(candidate, initial, args):
    if any(candidate["old_qa"][skill] < initial["old_qa"][skill] - args.qa_regression
           for skill in OLD_SKILLS):
        return False
    if candidate["copy"] < initial["copy"] - args.copy_regression:
        return False
    if candidate["language_loss"] > initial["language_loss"] + args.language_regression:
        return False
    from .compositional_curriculum import combined_accuracy
    if combined_accuracy(candidate["v08_grammar"]) < combined_accuracy(initial["v08_grammar"]) - args.grammar_regression:
        return False
    return True


def run_arm(args, mode, data, token, qa, copies, oldgrammar, oldgrammar_replay, replay, retention_text):
    torch.manual_seed(args.seed)
    model = load_model(args.init_from, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # The fixed arm sees only the first training format for every source pair.
    if mode == "fixed":
        # Every source pair appears in each format in a known contiguous order.
        pool = {skill: [e for i, e in enumerate(data["train"][skill]) if i % len(TRAIN_FORMATS) == 0]
                for skill in NEW_SKILLS}
    elif mode == "diverse":
        pool = data["train"]
    else:
        raise ValueError("invalid mode")
    initial = _retention(model, token, qa, copies, oldgrammar, retention_text)
    initial_new = evaluate(model, data["val"], token)
    best_score = aggregate(initial_new)["accuracy"]
    best_weights = copy.deepcopy(model.state_dict())
    best_step = 0
    best_metrics = {"new": initial_new, "retention": initial}
    history = []
    for step in range(1, args.steps + 1):
        slot = step % 10
        if slot == 0:
            x, y = sample_batch(replay, args.batch_size, model.cfg.context_size, args.device)
        elif slot == 3:
            old_skill = OLD_SKILLS[(step // 10) % 2]
            old_pool = qa["train"][old_skill]
            ix = torch.randint(0, len(old_pool), (args.batch_size,)).tolist()
            x, y = qa_batch([old_pool[i] for i in ix], token, args.device)
        elif slot == 5:
            old_pool = copies["train"]
            ix = torch.randint(0, len(old_pool), (args.batch_size,)).tolist()
            x, y = qa_batch([old_pool[i] for i in ix], token, args.device)
        elif slot in (7, 8):
            old_skill = OLD_SKILLS[(step // 10 + slot) % len(OLD_SKILLS)]
            old_pool = oldgrammar_replay[old_skill]
            ix = torch.randint(0, len(old_pool), (args.batch_size,)).tolist()
            x, y = qa_batch([old_pool[i] for i in ix], token, args.device)
        else:
            skill = NEW_SKILLS[(step // 10 + slot) % len(NEW_SKILLS)]
            new_pool = pool[skill]
            ix = torch.randint(0, len(new_pool), (args.batch_size,)).tolist()
            x, y = qa_batch([new_pool[i] for i in ix], token, args.device)
        model.train()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            validation = evaluate(model, data["val"], token)
            retention = _retention(model, token, qa, copies, oldgrammar, retention_text)
            valid = acceptable(retention, initial, args)
            avg = aggregate(validation)["accuracy"]
            selected = valid and avg > best_score
            if selected:
                best_weights, best_score, best_step = copy.deepcopy(model.state_dict()), avg, step
                best_metrics = {"new": validation, "retention": retention}
            record = {"step": step, "new": aggregate(validation),
                      "all_four": validation["complete_sentences"],
                      "retention": retention, "retention_gate": valid,
                      "selected": selected, "train_loss": round(loss.item(), 6)}
            history.append(record)
            print(f"{mode} step={step} new={record['new']} all_four={record['all_four']} "
                  f"qa={retention['old_qa']} copy={retention['copy']} "
                  f"grammar={round(sum(v['accuracy'] for v in retention['v08_grammar'].values()) / 2, 3)} "
                  f"lang={retention['language_loss']:.3f} selected={selected}", flush=True)
    model.load_state_dict(best_weights)
    return {"mode": mode, "best_step": best_step, "selected_validation": best_metrics["new"],
            "selected_validation_total": aggregate(best_metrics["new"]),
            "selected_retention": best_metrics["retention"],
            "training_updates": args.steps, "history": history}, model


def run(args):
    if min(args.steps, args.eval_every, args.batch_size, args.threads) < 1:
        raise ValueError("steps, eval_every, batch_size and threads must be positive")
    if not 0 < args.lr <= 0.01:
        raise ValueError("learning rate out of range")
    torch.set_num_threads(args.threads)
    data, manifest = build_dataset(args.dataset_seed, args.train_terms, args.eval_terms,
                                   args.train_pairs, args.copy_seed)
    token = ByteTokenizer()
    qa = old_examples(args.qa_seed)
    copies = copy_splits(args.copy_seed)
    oldgrammar = _v08_retention_cases(args.source_dataset_seed)
    oldgrammar_replay = _v08_rehearsal_cases(args.source_dataset_seed)
    replay = torch.tensor(token.encode(Path(args.replay).read_text(encoding="utf-8")), dtype=torch.long)
    heldout = torch.tensor(token.encode(Path(args.retention_val).read_text(encoding="utf-8")), dtype=torch.long)
    results, trained = {}, {}
    # Both arms start from the identical source weights and random-state seed.
    for mode in ("fixed", "diverse"):
        results[mode], trained[mode] = run_arm(args, mode, data, token, qa, copies,
                                               oldgrammar, oldgrammar_replay, replay, heldout)
    # No final-test questions or answers used before this point.
    for mode, model in trained.items():
        results[mode]["final_test"] = evaluate(model, data["test"], token)
        results[mode]["final_total"] = aggregate(results[mode]["final_test"])
        results[mode]["old_qa_final"] = per_skill_accuracy(model, qa["test"], token)
        results[mode]["copy_final"] = {k:v for k,v in score_copy(model, copies["test"], token).items() if k!="samples"}
        dest = Path(args.output_dir) / f"mentra-v0.9-{mode}.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                    "tokenizer": "utf8-bytes-v1", "source": args.init_from,
                    "best_step": results[mode]["best_step"], "mode": mode}, dest)
    source_model = load_model(args.init_from, args.device)
    before = evaluate(source_model, data["test"], token)
    results_dict = {"experiment": "mentra-v0.9-two-event-conditional-selection",
                    "manifest": manifest, "source_checkpoint": args.init_from,
                    "source_unseen_test": before,
                    "source_unseen_total": aggregate(before),
                    "settings": {"seed":args.seed, "dataset_seed":args.dataset_seed,
                                 "steps_per_arm":args.steps,"batch_size":args.batch_size,
                                 "lr":args.lr, "retention_windows":16,
                                 "mix":"50% novel four-way query, 20% V0.8 grammar, 10% QA, 10% copy, 10% language"},
                    "arms": results,
                    "limitations": ["Synthetic two-event sentences with 3/4-letter words from nine-letter alphabet",
                                    "Different surface diversity despite matched gradient steps",
                                    "Only two order labels first/last and two extraction roles",
                                    "Same event pairs across question variants and test templates (correlated)",
                                    "Test used only after validation-based checkpoint selection",
                                    "Cannot claim reasoning or real-world temporal understanding"]}
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results_dict, indent=2) + "\n", encoding="utf-8")
    print("FINAL", json.dumps({m: {"best_step": r["best_step"], "test":r["final_total"],
                                 "four_of_four":r["final_test"]["complete_sentences"]}
                                for m,r in results.items()}), flush=True)
    return results_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", default="checkpoints/seed808/mentra-v0.8-compositional.pt")
    parser.add_argument("--source-dataset-seed", type=int, default=808)
    parser.add_argument("--replay", default="data/language_v0.2/train.txt")
    parser.add_argument("--retention-val", default="data/language_v0.2/val.txt")
    parser.add_argument("--output-dir", default="checkpoints/seed909")
    parser.add_argument("--report", default="reports/order_v0.9_seed909.json")
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.00035)
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--dataset-seed", type=int, default=909)
    parser.add_argument("--train-terms", type=int, default=160)
    parser.add_argument("--eval-terms", type=int, default=24)
    parser.add_argument("--train-pairs", type=int, default=280)
    parser.add_argument("--qa-seed", type=int, default=1327)
    parser.add_argument("--copy-seed", type=int, default=202605)
    parser.add_argument("--qa-regression", type=float, default=0.1)
    parser.add_argument("--copy-regression", type=float, default=0.1)
    parser.add_argument("--language-regression", type=float, default=0.15)
    parser.add_argument("--grammar-regression", type=float, default=0.20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
