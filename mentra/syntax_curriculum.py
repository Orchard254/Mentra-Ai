"""V0.7: controlled transfer of span extraction across sentence structures.

The official V0.3 checkpoint is never modified. This is a research experiment
continuing from V0.6, with lexical and *structural* splits. Only validation
metrics select weights; unseen final templates are measured after selection.
"""

import argparse
import copy
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

from .copy_curriculum import ALPHABET, make_splits as copy_splits
from .evaluate import evaluate_bytes
from .model import MentraLM, ModelConfig
from .qa_data import SKILLS, examples as old_examples
from .span_curriculum import _unique_words
from .teach import per_skill_accuracy, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

# These structure families are separated by stage, not merely by actor/action.
TRAIN_TEMPLATES = (
    "{actor} did {action}.",
    "Today {actor} did {action}.",
    "{action} was done by {actor}.",
    "Log {actor}: {action}.",
)
VALIDATION_TEMPLATES = (
    "For {actor}, task {action}.",
    "Task {action}; agent {actor}.",
)
FINAL_TEST_TEMPLATES = (
    "{actor} completed {action}.",
    "Work {action} assigned to {actor}.",
    "At dawn {actor} chose {action}.",
)
QUESTION = {"who": "Who? ", "action": "Action? "}


def unique_lexicons(seed: int = 707, train_terms: int = 300, val_terms: int = 48,
                    test_terms: int = 48, copy_seed: int = 202605) -> dict:
    """Allocate words not used by the prior V0.5 copy or V0.6 span runs."""
    if min(train_terms, val_terms, test_terms) < 1:
        raise ValueError("split term counts must be positive")
    previous_v06 = set(_unique_words(606, 2 * (200 + 45 + 45), copy_seed))
    copy_seen = {x.text for part in copy_splits(copy_seed).values() for x in part}
    all_words = [a + b + c for a in ALPHABET for b in ALPHABET for c in ALPHABET]
    all_words += [a + b + c + d for a in ALPHABET for b in ALPHABET
                  for c in ALPHABET for d in ALPHABET]
    fresh = [w for w in all_words if w not in previous_v06 and w not in copy_seen]
    random.Random(seed).shuffle(fresh)
    target = 2 * (train_terms + val_terms + test_terms)
    if target > len(fresh):
        raise ValueError("requested more fresh lexemes than exist")
    lexicons = {}
    pos = 0
    for name, n in (("train", train_terms), ("val", val_terms), ("test", test_terms)):
        lexicons[name] = {"actors": fresh[pos:pos+n], "actions": fresh[pos+n:pos+2*n]}
        pos += 2*n
    return lexicons


def make_examples(seed: int = 707, train_terms: int = 300, eval_terms: int = 48,
                  train_pairs: int = 320) -> tuple[dict, dict]:
    """Return prompt/answer lessons plus a compact manifest.

    Validation uses held-out lexemes AND structures. Final test uses wholly
    distinct lexemes AND another set of unseen structures; it is generated
    but not accessed by the training routine until selection is frozen.
    """
    if train_pairs < 1:
        raise ValueError("train_pairs must be positive")
    vocab = unique_lexicons(seed, train_terms, eval_terms, eval_terms)
    datasets = {}
    for stage, templates in (("train", TRAIN_TEMPLATES),
                             ("val", VALIDATION_TEMPLATES),
                             ("test", FINAL_TEST_TEMPLATES)):
        actors = vocab[stage]["actors"]
        actions = vocab[stage]["actions"]
        rng = random.Random(seed + {"train": 1, "val": 2, "test": 3}[stage])
        if stage == "train":
            pairs = [(rng.choice(actors), rng.choice(actions)) for _ in range(train_pairs)]
        else:
            rng.shuffle(actors)
            rng.shuffle(actions)
            pairs = list(zip(actors, actions))
        by_skill = {skill: [] for skill in SKILLS}
        for actor, action in pairs:
            for template in templates:
                sentence = template.format(actor=actor, action=action)
                for skill, answer in (("who", actor), ("action", action)):
                    prompt = sentence + "\n" + QUESTION[skill]
                    if len((prompt + answer + "\n").encode("utf-8")) > 65:
                        raise AssertionError("V0.7 sample exceeds 64-token context")
                    by_skill[skill].append((prompt, answer, skill, sentence))
        datasets[stage] = by_skill
    flat = lambda stage: [e for skill in SKILLS for e in datasets[stage][skill]]
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert {e[1] for e in flat(a)}.isdisjoint({e[1] for e in flat(b)})
    assert set(TRAIN_TEMPLATES).isdisjoint(VALIDATION_TEMPLATES)
    assert set(TRAIN_TEMPLATES).isdisjoint(FINAL_TEST_TEMPLATES)
    assert set(VALIDATION_TEMPLATES).isdisjoint(FINAL_TEST_TEMPLATES)
    manifest = {
        "seed": seed, "train_terms_per_role": train_terms,
        "validation_terms_per_role": eval_terms, "test_terms_per_role": eval_terms,
        "train_sentence_pairs": train_pairs,
        "training_templates": TRAIN_TEMPLATES,
        "validation_templates": VALIDATION_TEMPLATES,
        "final_test_templates": FINAL_TEST_TEMPLATES,
        "examples": {s: {k: len(v) for k, v in sets.items()} for s, sets in datasets.items()},
        "lexicon_sha256": {s: hashlib.sha256("\n".join(vocab[s]["actors"]+vocab[s]["actions"]).encode()).hexdigest() for s in vocab},
        "lexical_exclusions": "All V0.5 copy splits and full generated V0.6 vocabulary pool",
    }
    return datasets, manifest


def batched_answers(model: MentraLM, prompts: list[str], token: ByteTokenizer,
                    limit: int = 8, batch_size: int = 32) -> list[str]:
    """Greedy generation grouped by equal input length, preserving positions."""
    if limit < 1 or batch_size < 1:
        raise ValueError("limit and batch_size must be positive")
    if not prompts:
        return []
    buckets = defaultdict(list)
    for idx, prompt in enumerate(prompts):
        ids = token.encode(prompt)
        if len(ids) > model.cfg.context_size:
            raise ValueError("prompt longer than context")
        buckets[len(ids)].append((idx, ids))
    outputs = [None] * len(prompts)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _, group in buckets.items():
                for offset in range(0, len(group), batch_size):
                    batch = group[offset:offset+batch_size]
                    tokens = torch.tensor([ids for _, ids in batch], dtype=torch.long,
                                          device=next(model.parameters()).device)
                    produced = [[] for _ in batch]
                    finished = [False] * len(batch)
                    for _ in range(limit):
                        logits, _ = model(tokens[:, -model.cfg.context_size:])
                        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        for i, value in enumerate(nxt[:, 0].tolist()):
                            if not finished[i]:
                                if value == 10:
                                    finished[i] = True
                                else:
                                    produced[i].append(value)
                        tokens = torch.cat((tokens, nxt), dim=1)
                        if all(finished):
                            break
                    for (index, _), byte_values in zip(batch, produced):
                        outputs[index] = token.decode(byte_values).strip()
    finally:
        model.train(was_training)
    return outputs


def score(model: MentraLM, questions: dict, token: ByteTokenizer,
          batch_size: int = 32) -> dict:
    result = {}
    for skill in SKILLS:
        items = questions[skill]
        output = batched_answers(model, [q[0] for q in items], token, batch_size=batch_size)
        matches = [pred == q[1] for pred, q in zip(output, items)]
        result[skill] = {"correct": sum(matches), "total": len(items),
                         "accuracy": round(sum(matches)/len(items), 6)}
    return result


def average(result: dict) -> float:
    return sum(result[s]["accuracy"] for s in SKILLS) / len(SKILLS)


def run(args: argparse.Namespace):
    if min(args.steps, args.eval_every, args.batch_size, args.threads) < 1:
        raise ValueError("steps, eval_every, batch_size and threads must be positive")
    if not (0 < args.lr <= 0.01):
        raise ValueError("invalid learning rate")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    source = torch.load(args.init_from, map_location="cpu", weights_only=True)
    if source.get("tokenizer") != "utf8-bytes-v1":
        raise ValueError("unexpected checkpoint tokenizer")
    cfg = ModelConfig(**source["config"])
    if cfg.context_size < 64:
        raise ValueError("64-byte context minimum")
    model = MentraLM(cfg).to(args.device)
    model.load_state_dict(source["model"])
    token = ByteTokenizer()
    datasets, manifest = make_examples(seed=args.dataset_seed,
                                       train_terms=args.train_terms,
                                       eval_terms=args.eval_terms,
                                       train_pairs=args.train_pairs)
    from .qa_data import QAExample
    train = {skill: [QAExample(prompt, answer, skill, sentence) for prompt, answer, skill, sentence in datasets["train"][skill]] for skill in SKILLS}
    old_qa = old_examples(args.qa_seed)
    copies = copy_splits(args.copy_seed)
    lang_train = torch.tensor(token.encode(Path(args.replay).read_text(encoding="utf-8")), dtype=torch.long)
    lang_val = torch.tensor(token.encode(Path(args.retention_val).read_text(encoding="utf-8")), dtype=torch.long)
    from .copy_curriculum import score_copy
    baseline_qa = per_skill_accuracy(model, old_qa["val"], token)
    baseline_copy = score_copy(model, copies["val"], token)["accuracy"]
    baseline_lang = evaluate_bytes(model, lang_val, windows=16)["loss"]
    val_before = score(model, datasets["val"], token)
    print(f"initial_transfer_validation={val_before} old_qa={baseline_qa} copy={baseline_copy:.3f} lang_loss={baseline_lang:.4f}", flush=True)
    best_weights = copy.deepcopy(model.state_dict())
    best_score = average(val_before)
    best_step = 0
    best_metrics = {"transfer": val_before, "old_qa": baseline_qa,
                    "copy": baseline_copy, "language_loss": baseline_lang}
    current_validation = val_before
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    for step in range(1, args.steps + 1):
        phase = step % 10
        if phase == 0:
            xx, yy = sample_batch(lang_train, args.batch_size, cfg.context_size, args.device)
        elif phase == 3:
            skill = SKILLS[(step // 10) % 2]
            pool = old_qa["train"][skill]
            idx = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            xx, yy = qa_batch([pool[i] for i in idx], token, args.device)
        elif phase == 5:
            pool = copies["train"]
            idx = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            xx, yy = qa_batch([pool[i] for i in idx], token, args.device)
        else:
            weakest = min(SKILLS, key=lambda s: (current_validation[s]["accuracy"], SKILLS.index(s)))
            chosen = weakest if phase in (2, 4, 6, 8) else SKILLS[step % 2]
            pool = train[chosen]
            idx = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            xx, yy = qa_batch([pool[i] for i in idx], token, args.device)
        model.train()
        _, loss = model(xx, yy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            current_validation = score(model, datasets["val"], token)
            qa_val = per_skill_accuracy(model, old_qa["val"], token)
            copy_val = score_copy(model, copies["val"], token)["accuracy"]
            language_val = evaluate_bytes(model, lang_val, windows=16)["loss"]
            acceptable = (all(qa_val[s] >= baseline_qa[s] - args.qa_regression for s in SKILLS)
                          and copy_val >= baseline_copy - args.copy_regression
                          and language_val <= baseline_lang + args.language_regression)
            transfer_mean = average(current_validation)
            selected = acceptable and transfer_mean > best_score
            if selected:
                best_weights = copy.deepcopy(model.state_dict())
                best_score = transfer_mean
                best_step = step
                best_metrics = {"transfer": current_validation, "old_qa": qa_val,
                                "copy": copy_val, "language_loss": language_val}
            entry = {"step": step, "transfer_validation": current_validation,
                     "previous_qa_validation": qa_val, "copy_validation": copy_val,
                     "language_validation_loss": language_val, "eligible": acceptable,
                     "selected": selected, "batch_loss": round(loss.item(), 6)}
            history.append(entry)
            print(f"step={step} val={current_validation} qa={qa_val} copy={copy_val:.3f} "
                  f"lang={language_val:.4f} selected={selected}", flush=True)
    model.load_state_dict(best_weights)
    # The final template and vocabulary split is not inspected before selection.
    final = score(model, datasets["test"], token)
    from .copy_curriculum import score_copy
    final_qa = per_skill_accuracy(model, old_qa["test"], token)
    final_copy = score_copy(model, copies["test"], token)
    old_model = MentraLM(cfg).to(args.device)
    old_model.load_state_dict(source["model"])
    baseline_final = score(old_model, datasets["test"], token)
    report = {
        "experiment": "mentra-v0.7-syntax-generalization", "source": args.init_from,
        "official_checkpoint_unchanged": "checkpoints/mentra-v0.3.pt",
        "dataset": manifest, "training_seed": args.seed,
        "steps": args.steps, "batch_size": args.batch_size, "learning_rate": args.lr,
        "baseline_transfer_validation": val_before,
        "best_step": best_step, "best_validation_metrics": best_metrics,
        "final_unseen_templates": final,
        "source_checkpoint_unseen_templates": baseline_final,
        "prior_qa_final": final_qa,
        "prior_copy_final": {k:v for k,v in final_copy.items() if k != "samples"},
        "log": history,
        "limitations": ["Short 3–4-letter synthetic words from a shared nine-letter alphabet",
                        "Known Who?/Action? questions, only sentence syntax varies",
                        "Single seed with no matched-compute fixed curriculum baseline",
                        "Final template test evaluated once after selecting weights",
                        "This is not evidence of broad language understanding"],
    }
    path = Path(args.report); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    checkpoint = Path(args.output); checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "model": model.state_dict(),
                "tokenizer": "utf8-bytes-v1", "source": args.init_from,
                "best_step": best_step}, checkpoint)
    print(f"best_step={best_step} final={final} source_final={baseline_final} "
          f"old_qa={final_qa} copy={final_copy['exact']}/{final_copy['total']}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", default="checkpoints/mentra-v0.6-span.pt")
    p.add_argument("--replay", default="data/language_v0.2/train.txt")
    p.add_argument("--retention-val", default="data/language_v0.2/val.txt")
    p.add_argument("--output", default="checkpoints/mentra-v0.7-syntax.pt")
    p.add_argument("--report", default="reports/syntax_v0.7.json")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=707)
    p.add_argument("--dataset-seed", type=int, default=707)
    p.add_argument("--train-terms", type=int, default=300)
    p.add_argument("--eval-terms", type=int, default=48)
    p.add_argument("--train-pairs", type=int, default=320)
    p.add_argument("--qa-seed", type=int, default=1327)
    p.add_argument("--copy-seed", type=int, default=202605)
    p.add_argument("--qa-regression", type=float, default=0.1)
    p.add_argument("--copy-regression", type=float, default=0.1)
    p.add_argument("--language-regression", type=float, default=0.15)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
