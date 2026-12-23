"""Disposable real-corpus check for the owner-supplied DS03-v1 pilot.

No production checkpoint, accepted ledger, sealed set or training-plan bypass.
Uses native adapter, frozen tokenizer, windows, objective, runtime and metrics.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from mentra.data.reasoning import to_native_document
from mentra.data.reasoning_schema import normalize_generated_record
from mentra.tokenization.bpe import ByteBPE

PILOT_SHA = "4f2a03e25bcbe2adbf3c571fa8b4c6b28cd255e388096a7c2bf84551341a5846"
REGISTRY_SHA = "28b5ed78b3a4d7ca889d87b1e6ea206940f83f019c9322cea8a12fc03f41fdfa"
TOKENIZER_SHA = "f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad"
TRAIN = (28, 32, 33, 37, 40, 53, 58, 63, 67, 78, 88, 94, 99, 107,
         118, 123, 127, 132, 178, 179, 186, 189, 238, 255)
DEV = (148, 158, 163, 170, 268, 270, 271, 279)


def _bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"input digest differs from the reviewed upload: {path.name}")
    return raw


def audit(pilot: Path, registry: Path, tokenizer_path: Path):
    raw = _bytes(pilot, PILOT_SHA)
    _bytes(registry, REGISTRY_SHA)
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    expected = {f"MENTRA-{i:03d}" for i in range(28, 298)}
    if len(rows) != 270 or {row["id"] for row in rows} != expected:
        raise ValueError("pilot ID inventory differs from the supplied registry")
    tokenizer = ByteBPE.load(tokenizer_path)
    if tokenizer.sha256 != TOKENIZER_SHA:
        raise ValueError("wrong frozen Mentra tokenizer")
    selected = {"train": [], "development": []}
    accepted, rejected = {}, {}
    for row in rows:
        number = int(row["id"][7:])
        batch = (number - 28) // 30 + 1
        # Derived solely from the uploaded merged file and verified ID ranges.
        # Never rewrite source bytes; this provenance is an adapter-only receipt.
        source = f"{pilot.name}:batch-{batch:02d}"
        split = "development" if number in DEV else "train"
        try:
            normalized = normalize_generated_record({**row, "source_document": source}, split=split)
            native = to_native_document(normalized, split=split, storage_location="disposable-local-smoke")
            # Override Dataset 01-specific receipts for this separately authorized pilot.
            native["provenance"] = f"DS03-v1:{source}"
            native["consent"] = "Owner-supplied pilot for disposable Mentra smoke testing only."
            ids = tokenizer.encode(native["text"], boundaries=True)
            if len(ids) - 1 > 8192 or tokenizer.decode(tokenizer.encode(native["text"])) != native["text"]:
                raise ValueError("complete trajectory fails frozen context or round-trip")
            if re.search(r"DATASET\s+REVIEW\s+ONLY|validation_review", native["text"], re.I):
                raise ValueError("review metadata leaked into supervision")
            accepted[row["id"]] = len(ids) - 1
            if number in TRAIN or number in DEV:
                selected[split].append(native)
        except ValueError as error:
            rejected[row["id"]] = str(error)
    if len(selected["train"]) != len(TRAIN) or len(selected["development"]) != len(DEV):
        raise ValueError("one or more fixed smoke selections failed the adapter")
    if {r["source_document"] for r in selected["train"]} & {r["source_document"] for r in selected["development"]}:
        raise ValueError("smoke source batch crosses split")
    report = {
        "scope": "disposable engineering only; not dataset approval or learning evidence",
        "pilot_sha256": PILOT_SHA, "registry_sha256": REGISTRY_SHA, "tokenizer_sha256": tokenizer.sha256,
        "archive_records": len(rows), "format_accepted": len(accepted), "format_rejected": len(rejected),
        "rejected_by_reason": dict(Counter(rejected.values())), "rejected_ids": rejected,
        "accepted_context_tokens": {"min": min(accepted.values()), "max": max(accepted.values())},
        "splits": {split: [{"id": d["id"], "sha256": d["sha256"], "tokens": accepted[d["id"]],
                             "language": d["language"]} for d in docs] for split, docs in selected.items()},
        "t4": "not run", "production_training": False,
    }
    return tokenizer, selected, report


def exercise_t4(tokenizer, selected):
    """Four disposable real-row updates; never register or save a model."""
    import torch
    from mentra.data.documents import validate_documents, windows
    from mentra.evaluation.language import next_token_metrics
    from mentra.inference.language import render_final_output
    from mentra.modeling.language import LanguageConfig, LanguageModel
    from mentra.training.objectives import lesson_batch_loss
    from mentra.training.runtime import _attention_context, _autocast, preflight_t4

    docs = selected["train"] + selected["development"]
    validate_documents(docs)
    longest = max(len(tokenizer.encode(d["text"], boundaries=True)) - 1 for d in docs)
    # Efficient SDPA's padded mask requires aligned strides on T4.
    length = ((longest + 127) // 128) * 128
    train, dev = (windows(selected[s], tokenizer, length, split=s) for s in ("train", "development"))
    for split, data in (("train", train), ("development", dev)):
        for record, targets, phases in zip(selected[split], data.targets, data.phase_ids):
            if any(not bool(((phases == i) & (targets != 0)).any()) for i in range(6)):
                raise ValueError("missing phase supervision")
            if bool((phases[targets == 0] != -1).any()) or int(phases[targets == 2][-1]) != 5:
                raise ValueError("padding or EOS phase mask mismatch")
            span = record["phase_spans"][0]["start_byte"]
            trajectory = record["text"].encode()[span:].decode()
            expected = trajectory.rsplit("\n\nFinal Answer:\n", 1)[1].strip()
            if render_final_output(trajectory, strict=True) != expected:
                raise ValueError("Phase 6 renderer mismatch")
    hardware = preflight_t4(context_size=8192)
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = LanguageModel(LanguageConfig.student()).to(device)
    model.gradient_checkpointing = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95), eps=1e-8, weight_decay=.1)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    before = next_token_metrics(model, dev, max_rows=None)
    updates = []
    # Four deterministic rows covering clean, false premise, missing input and combined cases.
    model.train()
    for identity in ("MENTRA-028", "MENTRA-067", "MENTRA-094", "MENTRA-238"):
        index = next(i for i, doc in enumerate(selected["train"]) if doc["id"] == identity)
        x = train.inputs[index:index+1].to(device)
        y = train.targets[index:index+1].to(device)
        phases = train.phase_ids[index:index+1].to(device)
        optimizer.zero_grad(set_to_none=True)
        weight_before = model.embedding.weight.detach().clone()
        with _attention_context(device):
            with _autocast(device):
                logits, _ = model(x)
                loss = lesson_batch_loss(logits, y, phases)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite real-corpus loss")
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not bool(norm > 0):
            raise RuntimeError("zero gradient")
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale or torch.equal(weight_before, model.embedding.weight):
            raise RuntimeError("optimizer step skipped")
        updates.append({"id": identity, "loss": float(loss.detach()), "gradient_norm": float(norm)})
    after = next_token_metrics(model, dev, max_rows=None)
    for metrics in (before, after):
        if (metrics["rows"] != len(selected["development"]) or len(metrics["phase_losses"]) != 6
                or not all(math.isfinite(value) for value in (metrics["loss"], *metrics["phase_losses"].values()))):
            raise RuntimeError("incomplete or non-finite development metrics")
    return {"status": "passed", "hardware": hardware, "sequence_length": length,
            "real_rows_checked": len(docs), "updates": updates,
            "dev_before": before, "dev_after": after,
            "checkpoint_saved": False, "ledger_touched": False,
            "full_production_continuation_tested": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("tests/fixtures/mentra-frozen-tokenizer.json"))
    parser.add_argument("--t4", action="store_true", help="run disposable CUDA checks; never production training")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report exists; preserve evidence and choose a new file")
    tokenizer, selected, report = audit(args.pilot, args.registry, args.tokenizer)
    failed = False
    if args.t4:
        try:
            report["t4"] = exercise_t4(tokenizer, selected)
        except (ValueError, RuntimeError) as error:
            report["t4"] = {"status": "failed", "error": str(error)}
            failed = True
    with args.report.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(json.dumps({"format_accepted": report["format_accepted"], "format_rejected": report["format_rejected"],
                      "train": len(TRAIN), "development": len(DEV),
                      "t4": report["t4"] if isinstance(report["t4"], str) else report["t4"]["status"],
                      "report": str(args.report)}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
