"""Build a frozen-tokenizer-compatible, split-safe V2 interaction lesson candidate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mentra.data.documents import load_documents, validate_documents
from mentra.tokenization.bpe import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
BASE_CORPUS = ROOT / "datasets/curricula/english/academy_native_v06_candidate/documents.jsonl"
TOKENIZER = ROOT / "runs/fresh-academy-v2/tokenizer.json"
OUTPUT = ROOT / "datasets/curricula/english/academy_native_v07_interaction_candidate"
CONCEPT = "teacher_emphasis_interaction"
CONSENT = (
    "Original in-project lesson examples authored for Mentra training under the "
    "owner's 2026-11-16 instruction; no third-party text."
)

TRAIN_TEMPLATES = (
    (
        "teacher identifies second item",
        "Teacher: In the pair {decoy} and {target}, repeat only the second word.",
    ),
    (
        "teacher contrasts old and new",
        "Teacher: Forget the earlier word {decoy}. The word I emphasize now is {target}; say only that.",
    ),
    (
        "teacher explicitly names emphasis",
        "Teacher: I mention {decoy}, then emphasize {target}. Reply with only the emphasized word.",
    ),
    (
        "teacher distinguishes request from decoy",
        "Teacher: Repeat {target} only. The nearby word {decoy} is not the answer.",
    ),
)
TRAIN_TARGETS = (
    "map", "fig", "hen", "jug", "key", "box", "net", "van",
    "cap", "bed", "cup", "fan", "leg", "pot", "sun", "web",
    "zip", "log", "mug", "pen", "rat", "top", "wig", "yak",
)
DEVELOPMENT_TEMPLATES = (
    (
        "teacher names emphasized item",
        "Teacher: The emphasized word for this turn is {target}. The other word, {decoy}, is only a decoy.",
    ),
    (
        "teacher gives contrast first",
        "Teacher: Do not repeat {decoy}; I want the word {target}, and that is the one I stress.",
    ),
)
DEVELOPMENT_TARGETS = ("ash", "bee", "cod", "dew", "elm", "fox", "gum", "hut")
TRANSFER_GROUPS = {
    "unseen_cue": (
        "Teacher: Echo the marked item [{target}] and leave {decoy} out.",
        ("ivy", "jam", "kit", "lap"),
    ),
    "target_not_last": (
        "Teacher: Repeat {target} only. I will finish with {decoy}, but that last word is not your answer.",
        ("mix", "nut", "oak", "pan"),
    ),
    "dialogue_history": (
        "Teacher: Earlier we repeated {old}. That was correct. Now ignore it and say only my newly stressed word: {target}.",
        ("rag", "six", "tin", "urn"),
    ),
}
RETENTION_GROUPS = {
    "single_letter": ("A", "D", "m", "R"),
    "short_sequence": ("BC", "FG", "xy", "NP"),
}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _record(identity: str, split: str, family: str, template: str, text: str) -> dict:
    return {
        "id": identity,
        "text": text,
        "license": "owner-authorized",
        "approved": True,
        "consent": CONSENT,
        "provenance": "mentra_original_authored_2026-11-16",
        "language": "en",
        "stage": "sentences",
        "family": family,
        "template_family": template,
        "version": "1.0.0",
        "storage_location": "datasets/curricula/english/academy_native_v07_interaction_candidate/documents.jsonl",
        "split": split,
        "concept_id": CONCEPT,
        "prerequisites": [],
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _history(index: int) -> list[str]:
    if index % 3 == 0:
        return []
    if index % 3 == 1:
        prior = ("sun", "map", "cup", "bed")[index % 4]
        return [
            f"Teacher: Repeat only {prior}.",
            f"Student: {prior}",
            "Teacher: Exactly right; you repeated only the requested word.",
        ]
    first, second = ("fig", "pen") if index % 2 else ("box", "van")
    return [
        f"Teacher: Repeat only {first}.",
        f"Student: {first}",
        "Teacher: Correct; that matched my request.",
        f"Teacher: Now repeat only {second}.",
        f"Student: {second}",
        "Teacher: Good; that response matched the new request.",
    ]


def _dialogue(prior: list[str], current_teacher_turn: str, answer: str) -> str:
    return "\n".join([*prior, current_teacher_turn, f"Student: {answer}"])


def _probe(identity: str, probe_type: str, concept: str, category: str,
           prompt: str, answer: str, decoy: str, family: str) -> dict:
    return {
        "id": identity,
        "prompt": prompt,
        "answer": answer,
        "choices": [answer, decoy],
        "split": "examination",
        "probe_type": probe_type,
        "concept_id": concept,
        "category": category,
        "family": family,
        "template_family": family + "-template",
        "answer_prefix": "",
    }


def _immutable(path: Path, raw: bytes) -> None:
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"refusing to overwrite immutable lesson artifact: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def _build_records() -> list[dict]:
    rows = []
    for index, target in enumerate(TRAIN_TARGETS):
        template_index = index % len(TRAIN_TEMPLATES)
        name, template = TRAIN_TEMPLATES[template_index]
        decoy = TRAIN_TARGETS[(index + 7) % len(TRAIN_TARGETS)]
        if decoy == target:
            raise AssertionError("training decoy must differ from the target")
        text = _dialogue(
            _history(index),
            template.format(target=target, decoy=decoy),
            target,
        )
        rows.append(_record(
            f"interaction-train-{index + 1:03d}", "train",
            f"interaction-train-family-{template_index + 1}",
            f"interaction-train-template-{template_index + 1}",
            text,
        ))

    for index, target in enumerate(DEVELOPMENT_TARGETS):
        template_index = index % len(DEVELOPMENT_TEMPLATES)
        name, template = DEVELOPMENT_TEMPLATES[template_index]
        decoy = DEVELOPMENT_TARGETS[(index + 3) % len(DEVELOPMENT_TARGETS)]
        prior = [f"Teacher: We previously repeated {DEVELOPMENT_TARGETS[(index + 5) % 8]}.",
                 f"Student: {DEVELOPMENT_TARGETS[(index + 5) % 8]}",
                 "Teacher: Correct; that was the earlier turn."]
        rows.append(_record(
            f"interaction-dev-{index + 1:03d}", "development",
            f"interaction-development-family-{template_index + 1}",
            f"interaction-development-template-{template_index + 1}",
            _dialogue(prior, template.format(target=target, decoy=decoy), target),
        ))
    return rows


def _build_probes() -> tuple[list[dict], list[dict]]:
    transfer = []
    number = 0
    for category, (template, targets) in TRANSFER_GROUPS.items():
        for index, target in enumerate(targets):
            decoy = targets[(index + 1) % len(targets)]
            prior = ""
            if category == "dialogue_history":
                prior = (
                    f"Teacher: Repeat {decoy}.\nStudent: {decoy}\n"
                    f"Teacher: Correct.\n"
                )
            current = template.format(target=target, decoy=decoy, old=decoy)
            prompt = prior + current + "\nStudent: "
            number += 1
            transfer.append(_probe(
                f"interaction-transfer-{number:02d}", "transfer", CONCEPT, category,
                prompt, target, decoy, f"interaction-sealed-transfer-{category}-{index + 1}",
            ))

    retention = []
    for category, targets in RETENTION_GROUPS.items():
        for index, target in enumerate(targets):
            prompt = f"Copy this exactly and stop: {target}\nStudent: "
            retention.append(_probe(
                f"interaction-retention-{category}-{index + 1}", "retention",
                "letters", category, prompt, target,
                "Z" if target != "Z" else "Q",
                f"interaction-sealed-retention-{category}-{index + 1}",
            ))
    return transfer, retention


def main() -> None:
    if OUTPUT.exists():
        raise ValueError(f"refusing to overwrite existing interaction corpus: {OUTPUT}")
    base = load_documents(BASE_CORPUS)
    lesson = _build_records()
    combined = [*base, *lesson]
    validate_documents(combined)
    tokenizer = ByteBPE.load(TOKENIZER)
    for row in lesson:
        ids = tokenizer.encode(row["text"])
        if tokenizer.decode(ids) != row["text"]:
            raise ValueError(f"frozen-tokenizer round-trip failed for {row['id']}")
    transfer, retention = _build_probes()
    all_ids = [row["id"] for row in transfer + retention]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("sealed probe IDs must be unique")
    for probe in transfer + retention:
        if probe["answer"] not in probe["choices"] or probe["answer"] == probe["choices"][1]:
            raise ValueError("probe answer and distractor must be distinct")
    combined_raw = "".join(
        json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
        for row in combined
    ).encode("utf-8")
    transfer_raw = "".join(
        json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
        for row in transfer
    ).encode("utf-8")
    retention_raw = "".join(
        json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
        for row in retention
    ).encode("utf-8")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    _immutable(OUTPUT / "documents.jsonl", combined_raw)
    _immutable(OUTPUT / "transfer-examination.jsonl", transfer_raw)
    _immutable(OUTPUT / "retention-examination.jsonl", retention_raw)
    preregistration = {
        "schema": "mentra-v2-teacher-interaction-v1",
        "status": "development-only lesson; not trained or mastery-certified",
        "objective": "given a connected text dialogue, respond only with the target in the latest teacher instruction and terminate the student turn",
        "concept_id": CONCEPT,
        "student_role": "generate student responses only; teacher feedback is historical context, never the current answer",
        "training_corpus_sha256": _sha256(combined_raw),
        "frozen_tokenizer_sha256": tokenizer.sha256,
        "training_items": len(TRAIN_TARGETS),
        "development_items": len(DEVELOPMENT_TARGETS),
        "transfer_sha256": _sha256(transfer_raw),
        "transfer_items": len(transfer),
        "retention_sha256": _sha256(retention_raw),
        "retention_items": len(retention),
        "transfer_acceptance": {
            "minimum_exact_and_terminated_accuracy_per_category": 0.75,
            "minimum_items_per_category": 4,
            "categories": list(TRANSFER_GROUPS),
        },
        "retention_policy": "parent-relative; only exact-and-terminated baseline passes count as previously demonstrated",
        "feedback_policy": "training dialogue praises only exact prior student responses; no wrong student response is used as a target",
        "training_policy": "new V2 lesson continuation from the accepted development root; frozen tokenizer; 15% previous-lesson rehearsal; sealed files excluded from the training corpus",
        "limitations": [
            "written text only; no audio, human social understanding, or broad dialogue claim",
            "source-family and structural leakage checks do not replace independent educator or semantic review",
            "the current native continuation objective is next-token loss over complete dialogue documents",
        ],
    }
    prereg_raw = (json.dumps(preregistration, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    _immutable(OUTPUT / "PREREGISTRATION.json", prereg_raw)
    readme = (
        "# Teacher-emphasis interaction lesson candidate\n\n"
        "Original written-dialogue TRAIN/DEVELOPMENT examples plus separate "
        "hash-pinned transfer and retention catalogs. The V2 frozen tokenizer "
        "is reused unchanged. See `PREREGISTRATION.json` for scope and gates. "
        "No result or mastery claim is implied.\n"
    )
    _immutable(OUTPUT / "README.md", readme.encode("utf-8"))
    print(json.dumps({
        "output": str(OUTPUT.relative_to(ROOT)),
        "corpus_sha256": _sha256(combined_raw),
        "train": len(TRAIN_TARGETS),
        "development": len(DEVELOPMENT_TARGETS),
        "transfer": len(transfer),
        "retention": len(retention),
        "tokenizer_sha256": tokenizer.sha256,
    }, indent=2))


if __name__ == "__main__":
    main()
