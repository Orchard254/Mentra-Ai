"""Native Mentra self-supervised reading rehearsal (research-only scratch candidates).

Read an M001 SQLite observation ledger, remove one observed word from each
sentence, and train the canonical MentraLM to fill it. These are PROGRAMMED
exercises with LEARNED model weights, not semantic understanding or Academy
checkpoint continuation. Read-only DB; never accepts a pretrained F1 parent.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

import torch

from ..memory.continual import STOP, WORDS
from ..modeling.transformer import MentraLM, ModelConfig
from ..tokenization.byte import ByteTokenizer


@dataclass(frozen=True)
class ReadingExample:
    prompt: str
    answer: str
    source: str
    observation_id: int


@dataclass(frozen=True)
class ReadingTrainOptions:
    database: Path
    train_sources: tuple[str, ...]
    val_sources: tuple[str, ...]
    output_dir: Path
    research_only: bool = False
    steps: int = 120
    seed: int = 17
    batch_size: int = 16
    learning_rate: float = 0.002
    context_size: int = 128
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 1


def _word_exercise(raw: str, note: list[str], source: str, observation_id: int,
                   context_size: int) -> ReadingExample | None:
    """Target from raw input, not external labels; notes are temporary, not truth."""
    words = list(WORDS.finditer(raw))
    if len(words) < 7 or note[:4] != [x.group() for x in words[:4]]:
        return None
    for match in reversed(words[4:]):
        answer = match.group()
        if not 3 <= len(answer.encode("utf-8")) <= 18 or answer.casefold() in STOP:
            continue
        if any(w.group().casefold() == answer.casefold() for w in words if w is not match):
            continue
        masked = raw[:match.start()] + "[MASK]" + raw[match.end():]
        prompt = f"MEM: {' '.join(note[:4])}\nREAD: {masked}\nWORD:"
        if len((prompt + answer + "\n").encode("utf-8")) - 1 > context_size:
            continue
        return ReadingExample(prompt=prompt, answer=answer + "\n", source=source,
                              observation_id=observation_id)
    return None


def read_examples(database: Path, sources: tuple[str, ...], context_size: int
                  ) -> tuple[list[ReadingExample], dict[str, str], set[str]]:
    """Read-only, validate every source row before generating the objective."""
    if not database.is_file():
        raise FileNotFoundError(database)
    if not sources or len(set(sources)) != len(sources) or any(not s.strip() for s in sources):
        raise ValueError("specify unique non-empty source IDs")
    uri = f"file:{quote(database.resolve().as_posix())}?mode=ro"
    examples: list[ReadingExample] = []
    hashes: dict[str, str] = {}
    raw_sentences: set[str] = set()
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        for source in sources:
            doc = db.execute("SELECT original,sha256 FROM documents WHERE source=?",
                             (source,)).fetchone()
            if doc is None:
                raise ValueError(f"unknown source: {source}")
            digest = hashlib.sha256(doc["original"].encode("utf-8")).hexdigest()
            if digest != doc["sha256"]:
                raise ValueError(f"source_integrity_failure: hash of {source} changed")
            hashes[source] = digest
            rows = db.execute("""SELECT o.id,o.start,o.end,o.raw,n.recalled_tokens
                                 FROM observations o LEFT JOIN notes n ON n.observation_id=o.id
                                 WHERE o.source=? ORDER BY o.ordinal""", (source,)).fetchall()
            for row in rows:
                if doc["original"][row["start"]:row["end"]] != row["raw"]:
                    raise ValueError("source_integrity_failure: observation text does not match span")
                if row["recalled_tokens"] is None:
                    raise ValueError("memory_integrity_failure: missing temporary note")
                try:
                    note = json.loads(row["recalled_tokens"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("memory_integrity_failure: invalid note JSON") from exc
                if not isinstance(note, list) or not all(isinstance(v, str) for v in note):
                    raise ValueError("memory_integrity_failure: invalid note token types")
                raw_sentences.add(row["raw"].casefold())
                item = _word_exercise(row["raw"], note, source, row["id"], context_size)
                if item is not None:
                    examples.append(item)
    return examples, hashes, raw_sentences


def _batch(examples: list[ReadingExample], context_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    token = ByteTokenizer()
    data = []
    for ex in examples:
        prefix = token.encode(ex.prompt)
        sentence = token.encode(ex.prompt + ex.answer)
        if len(sentence) - 1 > context_size or not prefix or not ex.answer:
            raise ValueError("training example exceeds native model context")
        x, y = sentence[:-1], sentence[1:]
        y[:len(prefix) - 1] = [-100] * (len(prefix) - 1)
        data.append((x, y))
    length = max(len(x) for x, _ in data)
    inputs = torch.zeros((len(data), length), dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    for i, (x, y) in enumerate(data):
        inputs[i, :len(x)] = torch.tensor(x)
        targets[i, :len(y)] = torch.tensor(y)
    return inputs, targets


def _loss(model: MentraLM, items: list[ReadingExample]) -> float:
    model.eval()
    with torch.no_grad():
        values = []
        for item in items:
            x, y = _batch([item], model.cfg.context_size)
            _, loss = model(x, y)
            values.append(float(loss.item()))
    return sum(values) / len(values)


@torch.no_grad()
def _decode(model: MentraLM, ex: ReadingExample) -> str:
    model.eval()
    x = torch.tensor([ByteTokenizer().encode(ex.prompt)], dtype=torch.long)
    received = []
    for _ in range(min(len(ex.answer.encode("utf-8")) + 3, 22)):
        logits, _ = model(x[:, -model.cfg.context_size:])
        next_id = int(logits[0, -1].argmax())
        if next_id == 10:
            break
        received.append(next_id)
        x = torch.cat([x, torch.tensor([[next_id]])], dim=1)
    return ByteTokenizer().decode(received)


def _accuracy(model: MentraLM, items: list[ReadingExample]) -> float:
    return sum(_decode(model, ex) == ex.answer.removesuffix("\n") for ex in items) / len(items)


def _fingerprint(model: MentraLM) -> str:
    h = hashlib.sha256()
    for key, t in sorted(model.state_dict().items()):
        h.update(key.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_reading(opts: ReadingTrainOptions) -> dict:
    """Train only a native scratch research candidate; F1 remains untouched."""
    if not opts.research_only:
        raise ValueError("reading-train requires --research-only; no accepted student continuation exists")
    if opts.steps < 1 or opts.steps > 2000 or opts.batch_size < 1 or opts.learning_rate <= 0:
        raise ValueError("invalid bounded training budget")
    if opts.output_dir.exists() and any(opts.output_dir.iterdir()):
        raise ValueError("output directory must be empty: preserve previous research candidate")
    if set(opts.train_sources) & set(opts.val_sources):
        raise ValueError("training and validation source IDs must not overlap")
    cfg = ModelConfig(context_size=opts.context_size, d_model=opts.d_model,
                      n_heads=opts.n_heads, n_layers=opts.n_layers)
    train, train_hashes, seen = read_examples(opts.database, opts.train_sources, cfg.context_size)
    val, val_hashes, heldout = read_examples(opts.database, opts.val_sources, cfg.context_size)
    if set(train_hashes.values()) & set(val_hashes.values()) or seen & heldout:
        raise ValueError("train/validation overlap: duplicate source digest or raw observation")
    if len(train) < 8 or len(val) < 4:
        raise ValueError("require >=8 training and >=4 held-out valid self-supervised observations")
    if len({e.answer for e in train}) < 2:
        raise ValueError("at least two different training answers are required")
    torch.set_num_threads(1)
    torch.manual_seed(opts.seed)
    model = MentraLM(cfg)
    initial = _fingerprint(model)
    initial_loss = _loss(model, val)
    exam = val[:min(20, len(val))]
    initial_accuracy = _accuracy(model, exam)
    majority = Counter(x.answer for x in train).most_common(1)[0][0]
    frequency_accuracy = sum(x.answer == majority for x in exam) / len(exam)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.learning_rate)
    history = []
    for step in range(1, opts.steps + 1):
        model.train()
        indices = torch.randint(len(train), (opts.batch_size,)).tolist()
        inputs, targets = _batch([train[i] for i in indices], cfg.context_size)
        _, loss = model(inputs, targets)
        if not math.isfinite(float(loss.item())):
            raise RuntimeError("non-finite reading rehearsal loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step in {1, opts.steps}:
            history.append({"step": step, "training_answer_loss": float(loss.item())})
    final = _fingerprint(model)
    if initial == final:
        raise RuntimeError("no native weight update occurred")
    trained_loss = _loss(model, val)
    trained_accuracy = _accuracy(model, exam)
    # Notes are an *input signal*; check whether the model actually uses them.
    no_notes = [ReadingExample(prompt=re.sub(r"^MEM:.*\n", "MEM: unknown\n", x.prompt),
                               answer=x.answer, source=x.source, observation_id=x.observation_id)
                for x in exam]
    no_note_acc = _accuracy(model, no_notes)
    # A missing/unfamiliar note prefix is out of distribution and cannot prove
    # useful memory. Permute EXISTING notes of equal byte length instead.
    prefixes = [re.match(r"^MEM: [^\n]*\n", ex.prompt).group() for ex in exam]
    shuffled = list(prefixes)
    eligible = 0
    for size in sorted({len(p.encode("utf-8")) for p in prefixes}):
        ids = [i for i, p in enumerate(prefixes) if len(p.encode("utf-8")) == size]
        if len(ids) >= 2:
            eligible += len(ids)
            for j, i in enumerate(ids):
                shuffled[i] = prefixes[ids[(j + 1) % len(ids)]]
    permuted_notes = [ReadingExample(prompt=shuffled[i] + ex.prompt[len(prefixes[i]):],
                                     answer=ex.answer, source=ex.source,
                                     observation_id=ex.observation_id)
                      for i, ex in enumerate(exam)]
    permuted_accuracy = _accuracy(model, permuted_notes) if eligible else None
    report = {
        "schema": "mentra.reading-rehearsal.v1", "disposition": "research_only_unaccepted_scratch_candidate",
        "objective": "native_self_supervised_observed_word_reconstruction",
        "native_model": asdict(cfg), "parameters": model.parameter_count(),
        "seed": opts.seed, "steps": opts.steps, "batch_size": opts.batch_size,
        "train_sources": train_hashes, "validation_sources": val_hashes,
        "train_exercises": len(train), "validation_exercises": len(val),
        "native_weight_sha_before": initial, "native_weight_sha_after": final,
        "validation_loss_before": initial_loss, "validation_loss_after": trained_loss,
        "heldout_exact_before": initial_accuracy, "heldout_exact_after": trained_accuracy,
        "heldout_exact_majority_word": frequency_accuracy,
        "heldout_exact_trained_with_ood_unknown_notes": no_note_acc,
        "heldout_exact_trained_with_permuted_known_notes": permuted_accuracy,
        "note_permutation_comparable_items": eligible,
        "note_use_demonstrated": (permuted_accuracy is not None and
                                  trained_accuracy > permuted_accuracy + 0.05),
        "note_diagnostic_warning": "OOD unknown-note drop alone does not demonstrate useful working memory; note permutation tests form sensitivity, not semantic understanding.",
        "history": history, "accepted_f1_accessed": False, "accepted_f1_retention_tested": False,
        "limitations": "Observed-word objective and target masking are programmed. This measures a small native text-completion candidate, not understanding or official reading/Academy mastery."
    }
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = opts.output_dir / "scratch-reading-candidate.pt"
    torch.save({"schema": report["schema"], "config": asdict(cfg),
                "model": model.state_dict(), "seed": opts.seed, "steps": opts.steps}, checkpoint)
    (opts.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
