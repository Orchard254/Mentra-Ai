"""V0.10: evaluate balanced contrastive teaching of first/last event roles.

Both arms train on *identical training examples* and equal gradient/batch budgets.
The control samples independent single-skill batches; treatment batches contain
complete four-way question groups for original and reversed event orders.
Whole-sentence four-of-four validation accuracy takes precedence over individual
question accuracy. Final-test questions are evaluated only after selection.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .compositional_curriculum import fresh_lexicons, load_model, combined_accuracy, exact_accuracy
from .copy_curriculum import ALPHABET, make_splits as copy_splits, score_copy
from .evaluate import evaluate_bytes
from .order_curriculum import (
    NEW_SKILLS, QUESTIONS, TRAIN_FORMATS, build_dataset as v09_dataset,
    fresh_vocab as v09_vocab, _v08_rehearsal_cases, _v08_retention_cases,
    evaluate as evaluate_orders, aggregate as aggregate_orders,
)
from .qa_data import QAExample, SKILLS as OLD_SKILLS, examples as old_examples
from .span_curriculum import _unique_words
from .syntax_curriculum import unique_lexicons as v07_lexicons
from .teach import per_skill_accuracy, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

# Training already uses structures V0.9 learned; *different* surface forms below
# are held out to test the first/last rule beyond those structures.
VALIDATION_FORMATS = (
    "At 1 {a1} {b1}; at 2 {a2} {b2}.",
    "{a1} {b1} followed by {a2} {b2}.",
)
FINAL_FORMATS = (
    "{a1}:{b1}; later {a2}:{b2}.",
    "Pair {a1} {b1}, then {a2} {b2}.",
)


def fresh_vocab_10(seed: int, *, train_terms: int = 128, eval_terms: int = 24,
                   copy_seed: int = 202605) -> dict:
    """Exclude all prior experiments, including V0.9 seeds 909/910/911.

    Uses a common shuffled lexicon and disjoint ranges for seeds 1010–1013 so
    their held-out examples do not overlap even at the lexical level.
    """
    if seed not in (1010, 1011, 1012, 1013):
        raise ValueError("V0.10 reproducibility protocol supports seeds 1010 through 1013")
    if min(train_terms, eval_terms) < 2:
        raise ValueError("Need at least two actors/actions for swaps")
    reserved = {e.text for rows in copy_splits(copy_seed).values() for e in rows}
    reserved.update(_unique_words(606, 580, copy_seed))
    for stage in v07_lexicons(707).values():
        reserved.update(stage["actors"] + stage["actions"])
    for old_seed in (808, 809):
        for stage in fresh_lexicons(old_seed, copy_seed=copy_seed).values():
            reserved.update(stage["actors"] + stage["actions"])
    for old_seed in (909, 910, 911):
        for stage in v09_vocab(old_seed, copy_seed=copy_seed).values():
            reserved.update(stage["actors"] + stage["actions"])
    pool = ["".join(parts) for n in (3, 4) for parts in itertools.product(ALPHABET, repeat=n)]
    pool = [w for w in pool if w not in reserved]
    random.Random(1010).shuffle(pool)
    per_run = 2 * (train_terms + 2 * eval_terms)
    if 4 * per_run > len(pool):
        raise ValueError("Not enough entirely fresh lexemes for two disjoint runs")
    start = (seed - 1010) * per_run
    selected = pool[start:start+per_run]
    result = {}
    index = 0
    for stage, n in (("train", train_terms), ("val", eval_terms), ("test", eval_terms)):
        result[stage] = {
            "actors": tuple(selected[index:index+n]),
            "actions": tuple(selected[index+n:index+2*n]),
        }
        index += 2*n
    assert len(set(w for part in result.values() for role in part.values() for w in role)) == per_run
    return result


def make_dataset(seed: int = 1010, *, train_terms: int = 128,
                 eval_terms: int = 24, train_pairs: int = 240) -> tuple[dict, dict]:
    """Build matched-pool control and contrastive examples; tests remain isolated.

    All eight questions for any sentence-pair+format are one 8-example group:
    four for original event order and four for swapped order. All groups are
    included in BOTH arms' training example pool; only batch grouping differs.
    """
    if train_pairs < 1:
        raise ValueError("train_pairs must be positive")
    old_formats = set(TRAIN_FORMATS)
    assert old_formats.isdisjoint(VALIDATION_FORMATS + FINAL_FORMATS)
    assert set(VALIDATION_FORMATS).isdisjoint(FINAL_FORMATS)
    words = fresh_vocab_10(seed, train_terms=train_terms, eval_terms=eval_terms)
    result = {}
    for stage, formats in (("train", TRAIN_FORMATS), ("val", VALIDATION_FORMATS),
                           ("test", FINAL_FORMATS)):
        actors, actions = words[stage]["actors"], words[stage]["actions"]
        rng = random.Random(seed + {"train": 1, "val": 2, "test": 3}[stage])
        if stage == "train":
            pairs = [tuple(rng.sample(actors, 2) + rng.sample(actions, 2))
                     for _ in range(train_pairs)]
        else:
            a, b = list(actors), list(actions)
            rng.shuffle(a)
            rng.shuffle(b)
            pairs = [(a[i], a[(i + 1) % len(a)], b[i], b[(i + 1) % len(b)])
                     for i in range(len(a))]
        per_skill = {skill: [] for skill in NEW_SKILLS}
        groups = []
        for a1, a2, b1, b2 in pairs:
            assert a1 != a2 and b1 != b2
            for fmt in formats:
                batch_group = []
                for first_a, last_a, first_b, last_b in (
                    (a1, a2, b1, b2), (a2, a1, b2, b1)
                ):
                    sentence = fmt.format(a1=first_a, a2=last_a, b1=first_b, b2=last_b)
                    answers = {"first_who": first_a, "last_who": last_a,
                               "first_action": first_b, "last_action": last_b}
                    for skill in NEW_SKILLS:
                        e = QAExample(sentence + "\n" + QUESTIONS[skill], answers[skill], skill, sentence)
                        if len((e.prompt + e.answer + "\n").encode("utf-8")) > 65:
                            raise ValueError("Example beyond 64-byte context")
                        batch_group.append(e)
                        per_skill[skill].append(e)
                assert len(batch_group) == 8
                groups.append(tuple(batch_group))
        result[stage] = {"skills": per_skill, "groups": groups}
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        x_words = {e.answer for skill in NEW_SKILLS for e in result[x]["skills"][skill]}
        y_words = {e.answer for skill in NEW_SKILLS for e in result[y]["skills"][skill]}
        assert x_words.isdisjoint(y_words)
    manifest = {"seed": seed, "training_formats": TRAIN_FORMATS,
                "validation_formats": VALIDATION_FORMATS, "final_formats": FINAL_FORMATS,
                "split_lexemes": {part: {k:len(v) for k,v in data.items()} for part,data in words.items()},
                "split_sha256": {part: hashlib.sha256("\n".join(data["actors"]+data["actions"]).encode()).hexdigest()
                                 for part,data in words.items()},
                "train_pairs": train_pairs, "source_group_size": 8,
                "same_train_pool_both_arms": True,
                "final_reverse_order": True}
    return result, manifest


def selection_rank(result: dict) -> tuple:
    """Prioritize complete four-answer correctness; then weakest role, then mean."""
    return (result["complete_sentences"]["correct"],
            min(result[skill]["accuracy"] for skill in NEW_SKILLS),
            aggregate_orders(result)["accuracy"])


def retention(model, token, previous_qa, previous_copy, previous_grammar,
              previous_order, language_val):
    return {
        "old_qa": per_skill_accuracy(model, previous_qa["val"], token),
        "copy": score_copy(model, previous_copy["val"], token)["accuracy"],
        "grammar": exact_accuracy(model, previous_grammar, token),
        "old_order": evaluate_orders(model, previous_order, token),
        "language_loss": evaluate_bytes(model, language_val, windows=12)["loss"],
    }


def passes_retention(candidate, initial, args):
    if any(candidate["old_qa"][skill] < initial["old_qa"][skill] - args.qa_regression
           for skill in OLD_SKILLS):
        return False
    if candidate["copy"] < initial["copy"] - args.copy_regression:
        return False
    if candidate["language_loss"] > initial["language_loss"] + args.language_regression:
        return False
    if combined_accuracy(candidate["grammar"]) < combined_accuracy(initial["grammar"]) - args.grammar_regression:
        return False
    if aggregate_orders(candidate["old_order"])["accuracy"] < aggregate_orders(initial["old_order"])["accuracy"] - args.order_regression:
        return False
    return True


def contrastive_batch(groups, batch_size, token, device):
    if batch_size % 8 != 0:
        raise ValueError("Contrastive group sampling requires batch size multiple of 8")
    ids = torch.randint(0, len(groups), (batch_size // 8,)).tolist()
    items = [item for i in ids for item in groups[i]]
    assert len(items) == batch_size
    return qa_batch(items, token, device)


def train_arm(args, mode, dataset, token, qa, copies, grammar_val, grammar_train,
              old_order_data, replay, language_val):
    if mode not in ("ordinary", "contrastive"):
        raise ValueError("Invalid experiment arm")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 55)
    model = load_model(args.init_from, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    initial_retention = retention(model, token, qa, copies, grammar_val,
                                  old_order_data["val"], language_val)
    initial_new = evaluate_orders(model, dataset["val"]["skills"], token)
    best_rank = selection_rank(initial_new)
    best_state, best_step = copy.deepcopy(model.state_dict()), 0
    best_retention, best_new = initial_retention, initial_new
    history = []
    flat_training = dataset["train"]["skills"]
    training_groups = dataset["train"]["groups"]
    prior_order_training = old_order_data["train"]
    for step in range(1, args.steps+1):
        slot = (step - 1) % 20
        if slot == 19:  # 5% old language
            x, y = sample_batch(replay, args.batch_size, model.cfg.context_size, args.device)
        elif slot == 17:  # 5% short-string copying
            pool = copies["train"]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], token, args.device)
        elif slot in (15, 16):  # 10% old QA
            skill = OLD_SKILLS[(step + slot) % len(OLD_SKILLS)]
            pool = qa["train"][skill]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], token, args.device)
        elif slot in (13, 14):  # 10% old grammar, training split only
            skill = OLD_SKILLS[(step + slot) % len(OLD_SKILLS)]
            pool = grammar_train[skill]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], token, args.device)
        elif slot in (10, 11, 12):  # 15% V0.9 prior order, training split only
            skill = NEW_SKILLS[(step + slot) % len(NEW_SKILLS)]
            pool = prior_order_training[skill]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], token, args.device)
        else:  # 50% V0.10: same example pool, different batching methodology
            if mode == "contrastive" and step > args.warmup_steps:
                x, y = contrastive_batch(training_groups, args.batch_size, token, args.device)
            else:
                skill = NEW_SKILLS[(step // 20 + slot) % len(NEW_SKILLS)]
                pool = flat_training[skill]
                ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
                x, y = qa_batch([pool[i] for i in ix], token, args.device)
        model.train()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate_orders(model, dataset["val"]["skills"], token)
            ret = retention(model, token, qa, copies, grammar_val,
                            old_order_data["val"], language_val)
            eligible = passes_retention(ret, initial_retention, args)
            rank = selection_rank(val)
            selected = eligible and rank > best_rank
            if selected:
                best_rank, best_state, best_step = rank, copy.deepcopy(model.state_dict()), step
                best_new, best_retention = val, ret
            entry = {"step": step, "validation_total": aggregate_orders(val),
                     "validation_four": val["complete_sentences"],
                     "worst_role_accuracy": rank[1], "retention_gate": eligible,
                     "selected": selected, "language_val_loss": ret["language_loss"],
                     "last_batch_loss": round(loss.item(), 6),
                     "retention": ret}
            history.append(entry)
            print(f"{mode} step={step} val={entry['validation_total']['correct']}/"
                  f"{entry['validation_total']['total']} allfour={entry['validation_four']['correct']}/"
                  f"{entry['validation_four']['total']} min={rank[1]:.3f} "
                  f"gate={eligible} selected={selected}",flush=True)
    model.load_state_dict(best_state)
    return {"mode": mode, "best_step": best_step, "selected_validation": best_new,
            "selected_retention": best_retention, "training_updates": args.steps,
            "history": history}, model


def run(args):
    if min(args.steps, args.eval_every, args.threads, args.batch_size) < 1:
        raise ValueError("Invalid training parameters")
    if args.batch_size % 8 != 0:
        raise ValueError("batch_size must be divisible by eight")
    if not 0 < args.lr <= 0.01:
        raise ValueError("Learning rate outside safe range")
    if args.warmup_steps < 0 or args.warmup_steps > args.steps:
        raise ValueError("warmup_steps must be between zero and steps")
    torch.set_num_threads(args.threads)
    dataset, manifest = make_dataset(args.dataset_seed, train_terms=args.train_terms,
                                     eval_terms=args.eval_terms, train_pairs=args.train_pairs)
    token = ByteTokenizer()
    qa, copies = old_examples(args.qa_seed), copy_splits(args.copy_seed)
    grammar_val = _v08_retention_cases(args.source_dataset_seed)
    grammar_train = _v08_rehearsal_cases(args.source_dataset_seed)
    old_order_data, _ = v09_dataset(args.previous_order_seed, copy_seed=args.copy_seed)
    replay = torch.tensor(token.encode(Path(args.replay).read_text(encoding="utf-8")), dtype=torch.long)
    language_val = torch.tensor(token.encode(Path(args.retention_val).read_text(encoding="utf-8")), dtype=torch.long)
    arms, models = {}, {}
    for mode in ("ordinary", "contrastive"):
        arms[mode], models[mode] = train_arm(args, mode, dataset, token, qa, copies,
                                             grammar_val, grammar_train, old_order_data,
                                             replay, language_val)
    # Neither arm has accessed final-test answers before this point.
    for mode, model in models.items():
        final = evaluate_orders(model, dataset["test"]["skills"], token)
        arms[mode]["final_test"] = final
        arms[mode]["final_total"] = aggregate_orders(final)
        arms[mode]["previous_qa_final"] = per_skill_accuracy(model, qa["test"], token)
        arms[mode]["previous_copy_final"] = {k:v for k,v in score_copy(model, copies["test"], token).items() if k!="samples"}
        dest = Path(args.output_dir) / f"mentra-v0.10-{mode}.pt"
        dest.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"config":asdict(model.cfg), "model":model.state_dict(),
                    "tokenizer":"utf8-bytes-v1", "source":args.init_from,
                    "best_step":arms[mode]["best_step"], "mode":mode}, dest)
    source = load_model(args.init_from,args.device)
    baseline = evaluate_orders(source, dataset["test"]["skills"], token)
    report = {"experiment":"mentra-v0.10-balanced-contrastive-first-last",
              "source_checkpoint":args.init_from,
              "manifest":manifest,
              "protocol":{"seed":args.seed,"dataset_seed":args.dataset_seed,
                          "steps_per_arm":args.steps,"batch_size":args.batch_size,"learning_rate":args.lr,
                          "curriculum":"55% new, 15% V0.9, 10% V0.8, 10% QA, 5% copy, 5% language",
                          "same_examples_both_arms":True,
                          "warmup_steps":args.warmup_steps,
                          "primary_checkpoint_metric":"complete four-answer sentences",
                          "secondary_metric":"minimum individual role accuracy",
                          "final_test_excluded_from_selection":True},
              "baseline_final":baseline,"arms":arms,
              "limitations":["Tiny three/four-character synthetic vocabulary and short grammar",
                             "Same held-out lexical pairs across swapped orders and question variants",
                             "Equal update/batch count, but each arm mixes examples differently",
                             "Old V0.9 checkpoint previously acquired some of the first/last task",
                             "Two seeds insufficient for formal statistical inference"]}
    out=Path(args.report);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("FINAL",json.dumps({m:{"best_step":r["best_step"],"final":r["final_total"],
                              "all_four":r["final_test"]["complete_sentences"]} for m,r in arms.items()}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from",default="checkpoints/seed910/mentra-v0.9-diverse.pt")
    p.add_argument("--previous-order-seed",type=int,default=910)
    p.add_argument("--source-dataset-seed",type=int,default=808)
    p.add_argument("--replay",default="data/language_v0.2/train.txt")
    p.add_argument("--retention-val",default="data/language_v0.2/val.txt")
    p.add_argument("--output-dir",default="checkpoints/seed1010")
    p.add_argument("--report",default="reports/contrastive_v0.10_seed1010.json")
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--warmup-steps",type=int,default=100)
    p.add_argument("--eval-every",type=int,default=200)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=0.00015)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=1010)
    p.add_argument("--dataset-seed",type=int,default=1010)
    p.add_argument("--train-terms",type=int,default=128)
    p.add_argument("--eval-terms",type=int,default=24)
    p.add_argument("--train-pairs",type=int,default=240)
    p.add_argument("--qa-seed",type=int,default=1327)
    p.add_argument("--copy-seed",type=int,default=202605)
    p.add_argument("--qa-regression",type=float,default=0.1)
    p.add_argument("--copy-regression",type=float,default=0.1)
    p.add_argument("--grammar-regression",type=float,default=0.20)
    p.add_argument("--order-regression",type=float,default=0.15)
    p.add_argument("--language-regression",type=float,default=0.15)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    run(p.parse_args())

if __name__=="__main__":
    main()
