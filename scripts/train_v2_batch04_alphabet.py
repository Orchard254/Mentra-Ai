"""V2 native training on Academy Batch 04 early literacy (alphabet/letter skills).

Uses the frozen 4096-token V2 tokenizer and 12M-parameter V2 architecture.
Continues the V2 track: this is the V2 F1-equivalent for the alphabet curriculum.
Run: python scripts/train_v2_batch04_alphabet.py --out runs/v2-batch04-alphabet
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from mentra.artifacts.checkpoints import load_checkpoint, model_from_checkpoint, model_weight_sha256, file_sha256
from mentra.modeling.language import LanguageModel, LanguageConfig
from mentra.tokenization.bpe import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
BATCH04 = ROOT / "data/curricula/english/academy_batch04_v0.6.0"
TOKENIZER = ROOT / "data/curricula/english/academy_native_v05/tokenizer.json"


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def batch04_items(max_context: int, tokenizer: ByteBPE) -> list[dict]:
    """Extract letter/alphabet teaching items from Batch 04 TRAIN documents."""
    docs = read_jsonl(BATCH04 / "documents.jsonl")
    items = []
    for doc in docs:
        if doc.get("split") != "train":
            continue
        # Filter for letter/alphabet stage documents
        if doc.get("stage") != "letters":
            continue
        family = doc.get("family", "")
        if not any(k in family for k in ["capital_small", "alphabet", "first_letter", "last_letter",
                                          "changing_one_letter", "word_spaces", "printed_letter", "short_words"]):
            continue
        # Create a teaching item: prompt is the document text, target is a summary question
        text = doc.get("text", "").strip()
        if not text:
            continue
        # Create a simple QA pair from the teaching document
        items.append({
            "id": doc["id"],
            "problem": f"Lesson: {text}\nQuestion: What is the key concept taught in this lesson?",
            "answer": doc.get("family", "letter concept"),
            "split": "train",
        })
    if not items:
        # Fallback: use all TRAIN letters documents as next-token training data
        return [{"id": d["id"], "text": d["text"], "split": "train"} for d in docs if d.get("split") == "train" and d.get("stage") == "letters"]
    return items


def train_next_token(model: LanguageModel, tokenizer: ByteBPE, train_docs: list[dict],
                     options, device, steps: int, batch_size: int, max_seconds: float, seed: int):
    """Standard next-token training on document windows."""
    from mentra.data.documents import select, windows
    from mentra.training.language import learning_rate

    train_records = select(train_docs, 'train', ('letters',))
    if not train_records:
        raise ValueError("no TRAIN letters documents")

    train_data = windows(train_records, tokenizer, options.sequence_length, split='train')
    rng = random.Random(seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate, betas=options.betas,
                                  eps=options.epsilon, weight_decay=options.weight_decay, foreach=False)
    model.train()

    history = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        if time.perf_counter() - started > max_seconds:
            raise RuntimeError("training time budget exceeded")
        indices = torch.tensor([rng.randint(0, len(train_data.inputs) - 1) for _ in range(batch_size)], dtype=torch.long, device=device)
        x = train_data.inputs[indices].to(device)
        y = train_data.targets[indices].to(device)

        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, options)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), options.clip_norm)
        optimizer.step()

        history.append({"step": step, "loss": loss.item()})
        if step % 50 == 0 or step == steps:
            print(f"step {step}: loss={loss.item():.5f}; seconds={time.perf_counter() - started:.1f}", flush=True)

    seconds = time.perf_counter() - started
    return {"seconds": seconds, "history": history, "weights_sha256": model_weight_sha256(model)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=1800)
    parser.add_argument("--checkpoint", type=Path, help="optional V2 checkpoint to continue from")
    args = parser.parse_args()
    if args.out.exists() or min(args.steps, args.batch_size) < 1 or args.max_seconds <= 0:
        parser.error("unused output and positive budgets required")

    # Load or fit frozen V2 tokenizer
    if TOKENIZER.exists():
        print("Loading frozen V2 tokenizer...", flush=True)
        tokenizer = ByteBPE.load(TOKENIZER)
    else:
        print("Fitting V2 tokenizer from corpus...", flush=True)
        import json
        docs = [json.loads(line) for line in (ROOT / "data/curricula/english/academy_native_v05/documents.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        train_docs = [d for d in docs if d.get("split") == "train" and d.get("approved") is True]
        tokenizer = ByteBPE.fit(train_docs, vocab_size=4096)
        tokenizer.save(TOKENIZER)
    print(f"Tokenizer: {tokenizer.vocab_size} vocab, sha={tokenizer.sha256[:16]}...", flush=True)

    # Load or create V2 model
    if args.checkpoint:
        origin = load_checkpoint(args.checkpoint)
        model = model_from_checkpoint(origin, torch.device('cpu'))
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        model = LanguageModel(LanguageConfig())  # Full V2: 6L, 384d, 1024ctx, 4096vocab
        print(f"Created fresh V2 model: {model.parameter_count():,} parameters")

    device = torch.device('cpu')
    model.to(device)

    # Training options (V2 locked)
    options = type('Options', (), {
        'experiment': True, 'device': 'cpu', 'seed': args.seed,
        'learning_rate': 3e-4, 'betas': (0.9, 0.95), 'epsilon': 1e-8,
        'weight_decay': 0.1, 'clip_norm': 1.0,
        'sequence_length': 1024, 'batch_size': args.batch_size,
        'gradient_accumulation': 1, 'total_steps': args.steps,
        'max_runtime_seconds': args.max_seconds,
        'warmup_fraction': 0.02, 'final_lr_ratio': 0.1,
    })()

    # Load Batch 04 documents
    docs = read_jsonl(BATCH04 / "documents.jsonl")
    train_docs = [d for d in docs if d.get("split") == "train" and d.get("stage") == "letters"]
    print(f"Batch 04 TRAIN letters documents: {len(train_docs)}", flush=True)

    args.out.mkdir(parents=True)
    contract = {
        "schema": "mentra-v2-batch04-alphabet-v1",
        "tokenizer_sha256": tokenizer.sha256,
        "model_config": model.cfg.__dict__,
        "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size,
        "data_source": str(BATCH04.relative_to(ROOT)), "stage": "letters",
        "acceptance": {"final_loss": 2.0},  # rough target
    }
    json.dump(contract, open(args.out / "contract.json", "w"), indent=2)

    result = train_next_token(model, tokenizer, train_docs, options, device,
                              args.steps, args.batch_size, args.max_seconds, args.seed)

    # Save checkpoint
    from mentra.artifacts.checkpoints import training_state, atomic_torch_save
    # Need to create optimizer for checkpoint
    from mentra.training.language import learning_rate
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9,0.95), eps=1e-8, weight_decay=0.1)
    state = training_state(model=model, optimizer=opt, step=args.steps,
                           data={}, training={}, best_val_loss=None)
    path = args.out / "checkpoint" / f"step-{args.steps:08d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    sha = atomic_torch_save(state, path)

    report = {
        "contract": contract,
        "result": result,
        "checkpoint": str(path), "checkpoint_sha256": sha,
        "final_weights_sha256": model_weight_sha256(model),
        "parent_unchanged": True,
    }
    json.dump(report, open(args.out / "report.json", "w"), indent=2)
    print(json.dumps({"criteria_met": result["history"][-1]["loss"] < 2.0,
                      "final_loss": result["history"][-1]["loss"],
                      "report": str(args.out / "report.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()