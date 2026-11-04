"""V0.8: controlled recombination of familiar grammar components.

Evaluation holds out *whole combinations* of familiar prefixes, role frames and
suffixes as well as lexemes. Validation combinations are used for checkpoint
selection; a distinct final-test combination set is accessed only afterward.

Two research arms start from the identical V0.7 weights and use the same SGD
steps, batch size, validation gates and language/QA/copy rehearsal. The
"restricted" control samples four full templates; the "compositional" arm
samples 26 permitted complete combinations. The comparison measures the value
of broader training diversity, NOT a claim of human linguistic composition.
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

from .copy_curriculum import ALPHABET, make_splits as copy_splits, score_copy
from .evaluate import evaluate_bytes
from .model import MentraLM, ModelConfig
from .qa_data import QAExample, SKILLS, examples as old_examples
from .span_curriculum import _unique_words
from .syntax_curriculum import batched_answers, unique_lexicons as previous_lexicons
from .teach import per_skill_accuracy, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

PREFIXES = ("", "Now ", "Today ", "At dawn ")
ROLE_FRAMES = (
    "{actor} did {action}",
    "{action} by {actor}",
    "Agent {actor} task {action}",
    "{actor} chose {action}",
)
SUFFIXES = (".", " here.", " today.")
DEFAULT_DATASET_SEED = 808


def split_combinations(seed: int = DEFAULT_DATASET_SEED):
    """All components appear in training, complete combinations never overlap."""
    universe = tuple(itertools.product(range(len(PREFIXES)),
                                       range(len(ROLE_FRAMES)),
                                       range(len(SUFFIXES))))
    # Reserve prior V0.7 exact full structures in training, never held-out
    # validation/final test. Index 2,0,0 = "Today actor did action."
    # 3,3,0 = the V0.7 final test structure (known from an earlier study).
    anchors = ((0,0,0), (1,1,1), (2,2,2), (3,3,0), (2,0,0))
    remaining = [comb for comb in universe if comb not in anchors]
    random.Random(seed).shuffle(remaining)
    # 26 train, 11 validation, 11 final test.
    train = anchors + tuple(remaining[:21])
    val = tuple(remaining[21:32])
    test = tuple(remaining[32:43])
    assert len(train) == 26 and len(val) == 11 and len(test) == 11
    assert len(set(train + val + test)) == len(universe)
    previous_exposed = {(0,0,0),(2,0,0),(3,3,0)}
    assert previous_exposed.issubset(train)
    assert previous_exposed.isdisjoint(val) and previous_exposed.isdisjoint(test)
    assert set(i for i, _, _ in train) == set(range(len(PREFIXES)))
    assert set(i for _, i, _ in train) == set(range(len(ROLE_FRAMES)))
    assert set(i for _, _, i in train) == set(range(len(SUFFIXES)))
    return {"train": train, "val": val, "test": test, "restricted": anchors[:4]}


def fresh_lexicons(seed: int = DEFAULT_DATASET_SEED, train_terms: int = 300,
                   eval_terms: int = 32, copy_seed: int = 202605):
    """Exclude all V0.5, V0.6 and V0.7 generated lexical strings."""
    if min(train_terms, eval_terms) < 1:
        raise ValueError("all lexicon split sizes must be positive")
    reserved = {row.text for subset in copy_splits(copy_seed).values() for row in subset}
    reserved.update(_unique_words(606, 2 * (200 + 45 + 45), copy_seed))
    # Covers every word generated for V0.7, including its test lexemes.
    for part in previous_lexicons(707).values():
        reserved.update(part["actors"])
        reserved.update(part["actions"])
    words = [a + b + c for a, b, c in itertools.product(ALPHABET, repeat=3)]
    words.extend("".join(parts) for parts in itertools.product(ALPHABET, repeat=4))
    words = [word for word in words if word not in reserved]
    random.Random(seed).shuffle(words)
    count = 2 * (train_terms + 2 * eval_terms)
    if count > len(words):
        raise ValueError("requested lexicon larger than previously unused pool")
    parts = {}
    pos = 0
    for split, size in (("train", train_terms), ("val", eval_terms), ("test", eval_terms)):
        parts[split] = {"actors": tuple(words[pos:pos+size]),
                        "actions": tuple(words[pos+size:pos+2*size])}
        pos += 2 * size
    assert len(set().union(*(set(part["actors"] + part["actions"])
                              for part in parts.values()))) == count
    return parts


def render(combination: tuple[int, int, int], actor: str, action: str) -> str:
    prefix, core, suffix = combination
    return PREFIXES[prefix] + ROLE_FRAMES[core].format(actor=actor, action=action) + SUFFIXES[suffix]


def make_lessons(dataset_seed: int = DEFAULT_DATASET_SEED,
                 train_terms: int = 300, eval_terms: int = 32,
                 train_pairs: int = 240):
    if train_pairs < 1:
        raise ValueError("train_pairs must be positive")
    combos = split_combinations(dataset_seed)
    vocab = fresh_lexicons(dataset_seed, train_terms, eval_terms)
    datasets = {}
    for stage in ("train", "val", "test"):
        actors, actions = vocab[stage]["actors"], vocab[stage]["actions"]
        rng = random.Random(dataset_seed + {"train": 1, "val": 2, "test": 3}[stage])
        if stage == "train":
            pairs = [(rng.choice(actors), rng.choice(actions)) for _ in range(train_pairs)]
        else:
            # Pair once per held-out actor/action; each pair appears across
            # combinations and skills. Those observations are correlated.
            shuffled_actors, shuffled_actions = list(actors), list(actions)
            rng.shuffle(shuffled_actors)
            rng.shuffle(shuffled_actions)
            pairs = list(zip(shuffled_actors, shuffled_actions))
        collections = {skill: [] for skill in SKILLS}
        selected_combos = combos[stage]
        for actor, action in pairs:
            for c in selected_combos:
                sentence = render(c, actor, action)
                for skill, answer, question in (("who", actor, "Who? "),
                                                ("action", action, "Action? ")):
                    prompt = sentence + "\n" + question
                    if len((prompt + answer + "\n").encode("utf-8")) > 65:
                        raise ValueError("sentence exceeds 64-token student context")
                    collections[skill].append(QAExample(prompt, answer, skill, sentence))
        datasets[stage] = collections
    manifest = {
        "dataset_seed": dataset_seed,
        "training_components": {"prefixes": PREFIXES, "role_frames": ROLE_FRAMES,
                                "suffixes": SUFFIXES},
        "combinations": {name: [list(c) for c in values] for name, values in combos.items()},
        "training_pairs": train_pairs,
        "lexicon_counts": {name: {key: len(values) for key, values in parts.items()}
                            for name, parts in vocab.items()},
        "examples": {stage: {s: len(datasets[stage][s]) for s in SKILLS}
                     for stage in datasets},
        "vocabulary_sha256": {stage: hashlib.sha256("\n".join(parts["actors"] + parts["actions"]).encode()).hexdigest()
                              for stage, parts in vocab.items()},
        "previous_vocabulary_excluded": ["V0.5", "V0.6", "V0.7"],
    }
    return datasets, manifest


def exact_accuracy(model: MentraLM, cases: dict, tokenizer: ByteTokenizer,
                   batch_size: int = 32):
    result = {}
    for skill in SKILLS:
        prompts = [example.prompt for example in cases[skill]]
        answers = batched_answers(model, prompts, tokenizer, limit=8, batch_size=batch_size)
        n = sum(prediction == example.answer for prediction, example in zip(answers, cases[skill]))
        result[skill] = {"correct": n, "total": len(prompts),
                         "accuracy": round(n / len(prompts), 6)}
    return result


def combined_accuracy(metrics: dict):
    correct = sum(metrics[skill]["correct"] for skill in SKILLS)
    total = sum(metrics[skill]["total"] for skill in SKILLS)
    return correct / total


def choose_train_pool(dataset: dict, combinations: dict, mode: str):
    if mode == "compositional":
        return dataset["train"]
    if mode != "restricted":
        raise ValueError("unknown experimental arm")
    examples = {skill: [] for skill in SKILLS}
    # Each training pair is enumerated in exactly the same 26-combination
    # order; take four anchored combinations for the fixed-template control.
    for skill in SKILLS:
        count = len(combinations["train"])
        selected_offsets = {i for i, combo in enumerate(combinations["train"])
                            if combo in combinations["restricted"]}
        examples[skill] = [item for i, item in enumerate(dataset["train"][skill])
                           if i % count in selected_offsets]
        assert examples[skill]
    return examples


def load_model(checkpoint: str, device: str):
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if source.get("tokenizer") != "utf8-bytes-v1":
        raise ValueError("unexpected byte tokenizer")
    cfg = ModelConfig(**source["config"])
    if cfg.context_size < 64:
        raise ValueError("this study requires a 64-byte context")
    model = MentraLM(cfg).to(device)
    model.load_state_dict(source["model"])
    return model


def run_arm(args, mode, dataset, manifest, tokenizer, text_replay, text_retention,
            old_qa, copy_examples):
    torch.manual_seed(args.seed)
    model = load_model(args.init_from, args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # Selection and retention are disjoint from the final-test pool.
    source_val = exact_accuracy(model, dataset["val"], tokenizer)
    old_val = per_skill_accuracy(model, old_qa["val"], tokenizer)
    copy_val = score_copy(model, copy_examples["val"], tokenizer)["accuracy"]
    language_val = evaluate_bytes(model, text_retention, windows=16)["loss"]
    best_weights = copy.deepcopy(model.state_dict())
    best_step = 0
    best_transfer = combined_accuracy(source_val)
    best_val = source_val
    best_retention = {"qa": old_val, "copy": copy_val, "language_loss": language_val}
    train = choose_train_pool(dataset, manifest["combinations"], mode)
    logs = []
    for step in range(1, args.steps + 1):
        slot = step % 10
        if slot == 0:
            x, y = sample_batch(text_replay, args.batch_size, model.cfg.context_size, args.device)
        elif slot == 3:
            skill = SKILLS[(step // 10) % len(SKILLS)]
            pool = old_qa["train"][skill]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], tokenizer, args.device)
        elif slot == 5:
            pool = copy_examples["train"]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], tokenizer, args.device)
        else:
            skill = SKILLS[step % len(SKILLS)]
            pool = train[skill]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], tokenizer, args.device)
        model.train()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            transfer = exact_accuracy(model, dataset["val"], tokenizer)
            qa_val = per_skill_accuracy(model, old_qa["val"], tokenizer)
            copying = score_copy(model, copy_examples["val"], tokenizer)["accuracy"]
            language_loss = evaluate_bytes(model, text_retention, windows=16)["loss"]
            gate = (all(qa_val[skill] >= old_val[skill] - args.qa_regression for skill in SKILLS)
                    and copying >= copy_val - args.copy_regression
                    and language_loss <= language_val + args.language_regression)
            accuracy = combined_accuracy(transfer)
            accepted = gate and accuracy > best_transfer
            if accepted:
                best_weights = copy.deepcopy(model.state_dict())
                best_step = step
                best_transfer, best_val = accuracy, transfer
                best_retention = {"qa": qa_val, "copy": copying, "language_loss": language_loss}
            entry = {"step": step, "validation": transfer,
                     "validation_accuracy": round(accuracy, 6),
                     "previous_qa_validation": qa_val, "copy_validation": copying,
                     "language_loss": language_loss, "regression_gate": gate,
                     "selected": accepted, "batch_loss": round(loss.item(), 6)}
            logs.append(entry)
            print(f"[{mode}] step={step} validation={transfer} qa={qa_val} "
                  f"copy={copying:.3f} language={language_loss:.4f} selected={accepted}",
                  flush=True)
    model.load_state_dict(best_weights)
    # No call to final set until both arms have fixed selected checkpoints.
    return {"mode": mode, "starting_validation": source_val,
            "selected_validation": best_val, "best_step": best_step,
            "best_retention": best_retention, "log": logs}, model


def run(args):
    if min(args.steps, args.eval_every, args.batch_size, args.threads) < 1:
        raise ValueError("all training and evaluation sizes must be positive")
    if not 0 < args.lr <= 0.01:
        raise ValueError("invalid learning rate")
    torch.set_num_threads(args.threads)
    dataset, manifest = make_lessons(args.dataset_seed, args.train_terms,
                                     args.eval_terms, args.train_pairs)
    tokenizer = ByteTokenizer()
    old_qa = old_examples(args.qa_seed)
    copy_examples = copy_splits(args.copy_seed)
    text_replay = torch.tensor(tokenizer.encode(Path(args.replay).read_text(encoding="utf-8")), dtype=torch.long)
    text_retention = torch.tensor(tokenizer.encode(Path(args.retention_val).read_text(encoding="utf-8")), dtype=torch.long)
    selected = {}
    models = {}
    for mode in ("restricted", "compositional"):
        selected[mode], models[mode] = run_arm(args, mode, dataset, manifest, tokenizer,
                                               text_replay, text_retention, old_qa, copy_examples)
    # No use of test prompts, labels or metrics prior to this point.
    for mode, model in models.items():
        selected[mode]["final_test"] = exact_accuracy(model, dataset["test"], tokenizer)
        selected[mode]["qa_final"] = per_skill_accuracy(model, old_qa["test"], tokenizer)
        selected[mode]["copy_final"] = {k:v for k,v in score_copy(model, copy_examples["test"], tokenizer).items() if k != "samples"}
        filename = Path(args.output_dir) / f"mentra-v0.8-{mode}.pt"
        filename.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                    "tokenizer": "utf8-bytes-v1", "source": args.init_from,
                    "best_step": selected[mode]["best_step"], "experimental_arm": mode}, filename)
    original = load_model(args.init_from, args.device)
    baseline_test = exact_accuracy(original, dataset["test"], tokenizer)
    results = {"experiment": "mentra-v0.8-compositional-recombination",
               "manifest": manifest,
               "starting_checkpoint": args.init_from,
               "baseline_unseen_combinations": baseline_test,
               "training": {"steps_per_arm": args.steps, "batch_size": args.batch_size,
                            "lr": args.lr, "seed": args.seed,
                            "mixture": "70% new, 10% QA, 10% copy, 10% language",
                            "validation_gates": {"qa_regression": args.qa_regression,
                                                 "copy_regression": args.copy_regression,
                                                 "language_regression": args.language_regression}},
               "arms": selected,
               "limitations": ["Tiny synthetic grammar; only 9 alphabet characters and two questions",
                               "Held-out whole combinations re-use familiar component parts",
                               "Training arms have same updates but different number of distinct example templates",
                               "A single seed and correlated examples per actor/action pair",
                               "Final test evaluated once only after both checkpoint decisions",
                               "Passing retention gates does not establish general language skill"]}
    dest = Path(args.report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY", {mode: {"best_step": selected[mode]["best_step"],
                              "val": selected[mode]["selected_validation"],
                              "test": selected[mode]["final_test"]} for mode in selected}, flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", default="checkpoints/mentra-v0.7-syntax.pt")
    p.add_argument("--replay", default="data/language_v0.2/train.txt")
    p.add_argument("--retention-val", default="data/language_v0.2/val.txt")
    p.add_argument("--output-dir", default="checkpoints")
    p.add_argument("--report", default="reports/compositional_v0.8.json")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--seed", type=int, default=808)
    p.add_argument("--dataset-seed", type=int, default=808)
    p.add_argument("--train-terms", type=int, default=300)
    p.add_argument("--eval-terms", type=int, default=32)
    p.add_argument("--train-pairs", type=int, default=240)
    p.add_argument("--qa-seed", type=int, default=1327)
    p.add_argument("--copy-seed", type=int, default=202605)
    p.add_argument("--qa-regression", type=float, default=0.1)
    p.add_argument("--copy-regression", type=float, default=0.1)
    p.add_argument("--language-regression", type=float, default=0.15)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
