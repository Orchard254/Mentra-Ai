"""Import the owner's reasoning primitives into new, split-safe Mentra V2 lessons.

This is a private, engineering-only curriculum adapter. It never changes the
original JSONL, consumes test_length for graduation, touches V1, or updates an
accepted checkpoint. Use --prepare-only before training; --resume reuses the
immutable launch and the existing attempt-first runner's recovery receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, load, tokenizer_from_state
from mentra.curriculum.coaching import guidance
from mentra.curriculum.progression import accepted_lessons, read_ledger, write_ledger
from mentra.data.lessons import Lesson, PARTITIONS, check_leakage, problem_signature
from mentra.inference.student import problem_prompt
from mentra.modeling.language import LanguageConfig
from mentra.orchestration.runner import run_lesson
from mentra.training.exercises import supervised

if __package__:
    from .start_fresh_strategy_student import Plan, model_config
    from .start_staged_strategy_student import verify_launch as verify_counting_launch
else:
    from start_fresh_strategy_student import Plan, model_config
    from start_staged_strategy_student import verify_launch as verify_counting_launch

DATASET = (Path(__file__).resolve().parents[1] / "data" / "curricula" /
           "mentra_reasoning_primitives_v01")
STAGES = ("same_different", "matching", "position", "quantity", "ordering", "relationships")
SCHEMA = "mentra-reasoning-import-v1"
SOURCE = {
    "source": "Mentra Reasoning Primitives v0.1.0; programmatic owner-provided examples",
    "license": "original_programmatic_owner_review",
    "verified": True,
    "authorized": True,  # Owner requested private engineering training, not publication.
}
HINTS = {
    "same_different": ("Read both items.", "Check every character and symbol.",
                       "Decide whether they match exactly."),
    "matching": ("Find the queried key or value.", "Inspect the provided pairs.",
                 "Return only the corresponding partner."),
    "position": ("Read the sequence in its displayed order.", "Locate the requested ordinal.",
                 "Return the item, or its position, as asked."),
    "quantity": ("Read which symbols are being counted.", "Count only the requested items.",
                 "Count each matching item exactly once."),
    "ordering": ("Read the requested direction.", "Compare each member of the sequence.",
                 "Arrange all members in the specified direction."),
    "relationships": ("Identify each named entity.", "Compare the directed relationships.",
                      "Follow the links to find the requested extreme or middle."),
}
REQUIRED_PARENT_SKILLS = {
    "strategy-quantity-small", "strategy-quantity-four",
    "strategy-quantity-five-stratified", "strategy-quantity-six-stratified",
}


def verified_source(root: Path = DATASET) -> tuple[dict, dict, dict]:
    """Verify original file checksums, every answer and all split boundaries."""
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != "0.1.0" or set(manifest.get("stages", {})) != set(STAGES):
        raise ValueError("unsupported reasoning-primitives source version")
    hashes = json.loads((root / "metadata" / "sha256_manifest.json").read_text(encoding="utf-8"))
    if "manifest.json" not in hashes or not all(
        (root / name).is_file() and file_sha256(root / name) == sha
        for name, sha in hashes.items()
    ):
        raise ValueError("original reasoning-primitives file checksum mismatch")
    spec = importlib.util.spec_from_file_location(
        "mentra_reasoning_oracle_v01", root / "generator" / "verify.py")
    if spec is None or spec.loader is None:
        raise ValueError("independent answer verifier unavailable")
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    all_rows = {}
    seen_ids, seen_prompts = set(), set()
    for split in ("train", "dev", "test_length"):
        rows, counts = defaultdict(list), Counter()
        file = root / split / "reasoning_drills.jsonl"
        for line_number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            record = json.loads(line)
            stage = record.get("stage")
            if (stage not in STAGES or record.get("split") != split or
                record.get("kind") != "reasoning_drill" or record.get("language") != "en" or
                record.get("license_status") != manifest.get("license_status") or
                type(record.get("level")) is not int or
                record["level"] not in ((4,) if split == "test_length" else (1, 2, 3))):
                raise ValueError(f"invalid source classification: {file}:{line_number}")
            problem, answer = record["prompt"], record["answer"]
            if (record["text"] != f"Question: {problem}\nAnswer: {answer}" or
                hashlib.sha256(record["text"].encode("utf-8")).hexdigest() !=
                    record["source_sha256"] or
                oracle.solve(stage, problem) != answer or
                record["id"] in seen_ids or problem in seen_prompts):
                raise ValueError(f"source label, hash or split overlap: {file}:{line_number}")
            seen_ids.add(record["id"]); seen_prompts.add(problem)
            rows[stage].append(record); counts[stage] += 1
        expected = manifest["counts"][split]
        if sum(counts.values()) != expected["records"] or dict(counts) != expected["by_stage"]:
            raise ValueError(f"reasoning-primitives count mismatch: {split}")
        all_rows[split] = dict(rows)
    return manifest, hashes, all_rows


def balanced_select(rows: list[dict], count: int, seed: int, stage: str, *,
                    excluded_ids: frozenset[str] = frozenset(),
                    excluded_signatures: frozenset[str] = frozenset()) -> list[dict]:
    """Select balanced, normalized-unique questions without using reserved prompts.

    The source corpus is literal-prompt unique, but the native Lesson guard
    normalizes case/terminal punctuation. Skip candidates whose normalized
    question matches any selected item or a reserved TRAIN, DEV, earlier
    examination, or length-test question. Never weaken the native guard.
    """
    rows = [row for row in rows if row["id"] not in excluded_ids]
    if not 1 <= count <= len(rows):
        raise ValueError("requested sample exceeds the original source partition")
    buckets = defaultdict(list)
    for item in rows:
        key = (item["answer"], item["level"]) if stage == "same_different" else ("", item["level"])
        buckets[key].append(item)
    for key in buckets:
        buckets[key].sort(key=lambda item: hashlib.sha256(
            f"{seed}/{stage}/{item['id']}".encode("utf-8")).hexdigest())
    selected = []
    occupied = set(excluded_signatures)
    answers = ("DIFFERENT", "SAME") if stage == "same_different" else ("",)
    keys_by_answer = {answer: sorted(k for k in buckets if k[0] == answer)
                      for answer in answers}
    while len(selected) < count:
        for answer in answers:
            candidates = keys_by_answer[answer]
            chosen_key = None
            for key in candidates:
                # Deterministically discard normalized duplicates, without
                # exposing protected DEV/EXAM questions as supervision.
                while buckets[key] and problem_signature(buckets[key][0]["prompt"]) in occupied:
                    buckets[key].pop(0)
                if buckets[key]:
                    chosen_key = key
                    break
            if chosen_key is None:
                raise ValueError(
                    f"not enough unique unreserved {stage}/{answer} questions for {count} examples"
                )
            item = buckets[chosen_key].pop(0)
            occupied.add(problem_signature(item["prompt"]))
            selected.append(item)
            candidates.append(candidates.pop(candidates.index(chosen_key)))
            if len(selected) == count:
                break
    return selected


def exercise(record: dict, split: str) -> dict:
    stage = record["stage"]
    ident = record["id"]
    family = (f"identity-{record['answer']}" if stage == "same_different"
              else f"level-{record['level']}")
    return {
        "id": f"primitive/{stage}/{split}/{ident}",
        "skill": f"primitive-{stage}", "problem": record["prompt"],
        "answer": record["answer"],
        "evaluator": "numeric" if stage == "quantity" else "exact",
        "explanation": HINTS[stage][-1],
        "hints": [{"level": n, "text": step}
                  for n, step in enumerate(HINTS[stage], 1)],
        "worked_steps": [*HINTS[stage], "Check the response against the question."],
        "difficulty": float(record["level"]), "family": family,
        "template": f"primitive/{stage}/{split}/level-{record['level']}",
        "generation_group": f"primitive/{stage}/{split}/{ident}",
        "source_group": f"primitive/{stage}/{split}/{ident}",
        "language": "en", "subject": "reasoning",
        "concepts": [stage, f"level-{record['level']}"],
        "provenance": SOURCE,
    }


def build_stage(root: Path, stage: str, previous: str | None, *,
                train: list[dict], dev: list[dict], plan: Plan) -> Path:
    """Map TRAIN to teaching, DEV to four disjoint engineering probes."""
    if stage not in STAGES or len(dev) % 10 or len(dev) < 40:
        raise ValueError("require a supported skill and at least 40 development items")
    root.mkdir(parents=True, exist_ok=False)
    diag = len(dev) // 10
    other = (len(dev) - diag) // 3
    if stage == "quantity":
        # The owner's original DEV has only two level-1 quantity questions.
        # Keep one in transfer and one in examination rather than exhausting
        # both on diagnostic probes and implicitly graduating without them.
        dev = list(dev)
        targets = (diag + other, diag + 2 * other)
        for target in targets:
            if dev[target]["level"] != 1:
                donor = next((i for i, row in enumerate(dev)
                              if row["level"] == 1 and i not in targets), None)
                if donor is None:
                    raise ValueError("quantity DEV lacks independent beginner transfer/exam items")
                dev[target], dev[donor] = dev[donor], dev[target]
    partition_rows = {
        "train": train,
        "diagnostic": dev[:diag],
        "validation": dev[diag:diag + other],
        "transfer": dev[diag + other:diag + 2 * other],
        "examination": dev[diag + 2 * other:],
    }
    for split in PARTITIONS:
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as dst:
            for record in partition_rows[split]:
                dst.write(json.dumps(exercise(record, split), ensure_ascii=False) + "\n")
    lesson = {
        "schema": "mentra-exercise-lesson-v1", "id": f"engineering/reasoning-primitives-v01/{stage}",
        "version": 1, "title": f"Reasoning primitive: {stage}",
        "stage": stage, "grade": "engineering", "subject": "reasoning",
        "language": "en", "skill": f"primitive-{stage}",
        "objectives": [f"Practice {stage} with independently solved examples"],
        "prerequisites": [f"primitive-{previous}"] if previous else [],
        "concept": f"Attempt-first learning for {stage}",
        "modality": "text", "input_format": "original reasoning-primitives prompts",
        "answer_format": "source-preserved exact answer",
        "data": {split: f"{split}.jsonl" for split in PARTITIONS},
        "training": {
            "steps": plan.steps, "batch_size": plan.batch_size, "gradient_accumulation": 1,
            "learning_rate": plan.learning_rate, "clip_norm": 1.0,
            "optimizer_policy": "reset", "max_seconds": plan.max_seconds,
            **({"decision_token_weight": 16.0} if stage == "same_different" else {}),
        },
        "hint_policy": {"max_level": 3, "attempts_per_level": 1,
                        "max_attempts": 5, "diagnostic_feedback": False},
        "replay": {"fraction": .4},
        "evaluation": {"max_new_tokens": 64 if stage == "ordering" else 32},
        "graduation": {"transfer": .75, "examination": .75, "retention": .75,
                       "max_retention_drop": .10,
                       "per_family": (
                           {"identity-SAME": .75, "identity-DIFFERENT": .75}
                           if stage == "same_different" else
                           {f"level-{level}": .75 for level in (1, 2, 3)}
                       )},
        "provenance": SOURCE, "engineering_only": True,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(lesson, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Lesson.load(path)
    return path


def accepted_counting_parent(source: Path) -> dict:
    """Only the accepted six-count lineage can initialize this adapter."""
    source = Path(source).resolve()
    launch = json.loads((source / "launch.json").read_text(encoding="utf-8"))
    if launch.get("program") != "quantity-stratified" or launch.get("prepare_only"):
        raise ValueError("expected an accepted quantity-stratified source run")
    verify_counting_launch(source, launch)
    ledger = read_ledger(source / "lineage" / "ledger.json")
    if (not ledger["engineering_only"] or ledger.get("active") or
        set(ledger["competencies"]) != REQUIRED_PARENT_SKILLS):
        raise ValueError("source has unaccepted or active counting skills")
    latest = ledger["competencies"]["strategy-quantity-six-stratified"]
    if not any(row.get("run_id") == latest["run_id"] and
               row.get("status") == "accepted_engineering" and
               row.get("candidate", {}).get("sha256") == ledger["safe_checkpoint"]["sha256"]
               for row in ledger["history"]):
        raise ValueError("counting safe checkpoint is not the accepted six-count candidate")
    accepted_lessons(ledger)
    return ledger


def prepare(out: Path, plan: Plan, *, source: Path | None,
            prepare_only: bool, train_per_stage: int, dev_per_stage: int,
            dataset: Path = DATASET,
            exclude_dev_from: tuple[Path, ...] = ()) -> dict:
    """Freeze verified source, selected IDs, lesson hashes and accepted parent."""
    out = Path(out).resolve()
    if out.exists():
        raise ValueError(f"output already exists: {out}")
    plan.validate()
    if not 2 <= train_per_stage <= 240 or dev_per_stage < 40 or dev_per_stage % 10:
        raise ValueError("train-per-stage must be 2..240; dev-per-stage multiple of ten >=40")
    manifest, hashes, rows = verified_source(dataset)
    excluded = {stage: set() for stage in STAGES}
    excluded_signatures = {stage: set() for stage in STAGES}
    dev_index = {stage: {row["id"]: row for row in rows["dev"][stage]}
                 for stage in STAGES}
    excluded_launches = {}
    for old_run in exclude_dev_from:
        old_run = Path(old_run).resolve()
        old_launch_path = old_run / "launch.json"
        old = json.loads(old_launch_path.read_text(encoding="utf-8"))
        if (old.get("schema") != SCHEMA or old.get("version") != manifest["version"]
                or old.get("source_hashes") != hashes
                or Path(old["source"]).resolve() != Path(dataset).resolve()
                or set(old.get("selected", {})) != set(STAGES)):
            raise ValueError(f"excluded run is not the same verified dataset: {old_run}")
        for stage in STAGES:
            ids = old["selected"][stage]["dev"]
            if not isinstance(ids, list) or len(ids) != len(set(ids)):
                raise ValueError(f"invalid excluded DEV identifiers: {stage}")
            allowed = {record["id"] for record in rows["dev"][stage]}
            if not set(ids) <= allowed:
                raise ValueError(f"excluded DEV identifiers are not from original source: {stage}")
            # The previous launch prepared all six lessons, but the runner
            # stops at the first rejected stage. Reserve DEV examples only
            # for stages that actually opened a neural run. Unattempted
            # lessons did not expose any evaluation answers and may reuse
            # their scarce original DEV records (especially quantity L1).
            attempted = old_run / "runs" / stage / "contract.json"
            if attempted.is_file():
                excluded[stage].update(ids)
                excluded_signatures[stage].update(
                    problem_signature(dev_index[stage][identity]["prompt"])
                    for identity in ids
                )
        excluded_launches[str(old_launch_path)] = file_sha256(old_launch_path)
    source_ledger = accepted_counting_parent(source) if source else None
    if not prepare_only and not source_ledger:
        raise ValueError("training must continue from the accepted counting lineage")
    if source_ledger:
        parent = source_ledger["safe_checkpoint"]
        snapshot = load(parent["path"], expected_sha256=parent["sha256"])
        if snapshot["config"] != asdict(LanguageConfig(**model_config(plan))):
            raise ValueError("continuation model architecture differs from accepted checkpoint")
        tokenizer = tokenizer_from_state(snapshot)
    else:
        tokenizer = None  # Prepare-only tokenizer must have actual TRAIN receipts.
    # The corpus's literal-prompt uniqueness does not imply uniqueness
    # under Lesson.problem_signature (casefold and terminal punctuation).
    # Protect the entirety of length_test; do not train against its
    # case/punctuation-equivalent variants either.
    protected = {problem_signature(row["prompt"])
                 for stage_rows in rows["test_length"].values() for row in stage_rows}
    prior = [ex for lesson in accepted_lessons(source_ledger)
             for ex in lesson.exercises] if source_ledger else []
    occupied = protected | {problem_signature(ex.problem) for ex in prior}
    out.mkdir(parents=True)
    lessons = []
    selected = {}
    previous = None
    for stage in STAGES:
        train = balanced_select(
            rows["train"][stage], train_per_stage, plan.seed, stage,
            excluded_signatures=frozenset(
                occupied | excluded_signatures[stage]))
        train_signatures = {problem_signature(row["prompt"]) for row in train}
        dev = balanced_select(
            rows["dev"][stage], dev_per_stage, plan.seed, stage,
            excluded_ids=frozenset(excluded[stage]),
            excluded_signatures=frozenset(
                occupied | train_signatures | excluded_signatures[stage]))
        occupied.update(train_signatures)
        occupied.update(problem_signature(row["prompt"]) for row in dev)
        path = build_stage(out / "lessons" / stage, stage, previous,
                           train=train, dev=dev, plan=plan)
        lesson = Lesson.load(path)
        lessons.append((stage, path, lesson))
        selected[stage] = {
            "train": [r["id"] for r in train], "dev": [r["id"] for r in dev],
            "unused_length_test": len(rows["test_length"][stage]),
        }
        previous = stage
    if tokenizer is None:
        from mentra.tokenization.bpe import ByteBPE
        tokenizer = ByteBPE(
            (), tuple((ex.id, ex.fingerprint) for ex in lessons[0][2].split("train"))
        )
    check_leakage(prior + [e for _, _, lesson in lessons for e in lesson.exercises])
    for _, _, lesson in lessons:
        for ex in lesson.split("train"):
            supervised(ex, tokenizer, 512, assistance=guidance(ex, 3))
        for part in ("diagnostic", "validation", "transfer", "examination"):
            for ex in lesson.split(part):
                if len(tokenizer.encode(problem_prompt(ex.problem))) + 1 > 512:
                    raise ValueError(f"evaluation question exceeds context: {ex.id}")
                if len(tokenizer.encode(ex.answer)) + 1 > lesson.manifest["evaluation"]["max_new_tokens"]:
                    raise ValueError(f"answer budget insufficient: {ex.id}")
    if source_ledger and not prepare_only:
        write_ledger(out / "lineage" / "ledger.json", source_ledger)
    launch = {
        "schema": SCHEMA, "source": str(Path(dataset).resolve()),
        "source_hashes": hashes, "version": manifest["version"],
        "continue_from": str(Path(source).resolve()) if source else None,
        "source_ledger_digest": source_ledger["digest"] if source_ledger else None,
        "initial": source_ledger["safe_checkpoint"] if source_ledger else None,
        "prepare_only": prepare_only, "plan": asdict(plan),
        "selected": selected,
        "excluded_previous_runs": excluded_launches,
        "excluded_dev_counts": {stage: len(excluded[stage]) for stage in STAGES},
        "normalized_signature_isolation": True,
        "lessons": [{"stage": stage, "manifest": str(path), "hash": lesson.sha256}
                    for stage, path, lesson in lessons],
    }
    atomic_json(launch, out / "launch.json")
    return launch


def verify_launch(out: Path, launch: dict) -> None:
    """Fail closed if training sources, trusted head, or lesson files change."""
    if launch.get("schema") != SCHEMA or launch.get("prepare_only"):
        raise ValueError("not an executable reasoning-primitives launch")
    source = Path(launch["source"])
    for old_path, digest in launch.get("excluded_previous_runs", {}).items():
        if file_sha256(old_path) != digest:
            raise ValueError("excluded previous run metadata changed after launch")
    for name, sha in launch["source_hashes"].items():
        if file_sha256(source / name) != sha:
            raise ValueError(f"reasoning source changed: {name}")
    parent = accepted_counting_parent(Path(launch["continue_from"]))
    if parent["digest"] != launch["source_ledger_digest"] or parent["safe_checkpoint"] != launch["initial"]:
        raise ValueError("accepted counting parent changed")
    current = read_ledger(out / "lineage" / "ledger.json")
    for skill, evidence in parent["competencies"].items():
        if current["competencies"].get(skill) != evidence:
            raise ValueError(f"accepted counting evidence lost: {skill}")
    if [row["stage"] for row in launch["lessons"]] != list(STAGES):
        raise ValueError("reasoning curriculum stage sequence changed")
    for row in launch["lessons"]:
        if Lesson.load(row["manifest"]).sha256 != row["hash"]:
            raise ValueError(f"lesson changed after freeze: {row['stage']}")


def execute(out: Path, plan: Plan, *, source: Path | None, resume: bool = False,
            prepare_only: bool = False, train_per_stage: int = 30,
            dev_per_stage: int = 80,
            exclude_dev_from: tuple[Path, ...] = ()) -> dict:
    out = Path(out).resolve()
    if resume:
        launch = json.loads((out / "launch.json").read_text(encoding="utf-8"))
    else:
        launch = prepare(out, plan, source=source, prepare_only=prepare_only,
                         train_per_stage=train_per_stage, dev_per_stage=dev_per_stage,
                         exclude_dev_from=exclude_dev_from)
    if prepare_only:
        return {"status": "prepared", "stages": list(STAGES),
                "selected_train_per_stage": train_per_stage,
                "selected_dev_per_stage": dev_per_stage,
                "length_test_used_for_training": False,
                "launch": str(out / "launch.json")}
    verify_launch(out, launch)
    plan = Plan(**launch["plan"])
    history = []
    status = "complete"
    for index, item in enumerate(launch["lessons"], 1):
        stage = item["stage"]
        run_dir = out / "runs" / stage
        print(f"STAGE {index}/{len(STAGES)}: {stage}", flush=True)
        report = run_lesson(
            item["manifest"], run_dir, out / "lineage" / "ledger.json",
            checkpoint=launch["initial"]["path"] if index == 1 else None,
            checkpoint_sha256=launch["initial"]["sha256"] if index == 1 else None,
            experiment=True, seed=plan.seed, device=plan.device,
            method="attempt-first", resume=(run_dir / "contract.json").exists(),
        )
        if report.get("status") == "interrupted_for_recovery":
            status = "interrupted"
            history.append({"stage": stage, "updates": report["training"]["costs"]["updates"]})
            break
        transfer = report["assessments"]["transfer"]
        predictions = {
            family: Counter(
                item["response"]["continuation"]
                for item in transfer["raw"] if item["family"] == family
            ).most_common(5)
            for family in sorted(transfer["by_family"])
        }
        unterminated = sum(
            not item["response"]["terminated"] for item in transfer["raw"]
        )
        row = {"stage": stage, "decision": report["decision"]["status"],
               "reasons": report["decision"]["reasons"],
               "transfer_accuracy": transfer["accuracy"],
               "family_accuracy": transfer["by_family"],
               "predictions_by_family": predictions,
               "unterminated_responses": unterminated}
        history.append(row)
        print(f"  Transfer {transfer['accuracy']:.1%}; decision {row['decision']}", flush=True)
        print(f"  Predictions by family: {predictions}; "
              f"unterminated responses: {unterminated}", flush=True)
        if row["decision"] != "accepted_engineering":
            status = "stopped_on_unmet_prerequisite"
            print("STOP: previous accepted checkpoint preserved.", flush=True)
            break
    return {
        "status": status, "engineering_only": True, "stage_order": list(STAGES),
        "results": history, "safe_ledger": str(out / "lineage" / "ledger.json"),
        "length_test_used_for_training": False,
        "limitations": ["Source is synthetic and test_length is public, not a sealed exam.",
                        "This is an incremental engineering curriculum, not Academy graduation."],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-per-stage", type=int, default=30)
    parser.add_argument("--exclude-dev-from", type=Path, action="append", default=[],
                        help="exclude all DEV examples of earlier reasoning runs, including used exams")
    parser.add_argument("--dev-per-stage", type=int, default=80)
    parser.add_argument("--steps-per-stage", type=int, default=300)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    if args.resume and (args.continue_from or args.prepare_only or args.exclude_dev_from or
                        args.steps_per_stage != 300 or args.train_per_stage != 30 or
                        args.dev_per_stage != 80 or args.device != "cpu"):
        parser.error("resume uses immutable launch settings; supply only --resume and --out")
    if not args.resume and not args.prepare_only and not args.continue_from:
        parser.error("training requires --continue-from with a trusted accepted counting run")
    # The Plan train_cases cap controls synthetic lesson generation, not
    # the size of externally verified, separately selected TRAIN data.
    plan = Plan(steps=args.steps_per_stage, device=args.device,
                train_cases=min(args.train_per_stage, 30))
    try:
        result = execute(args.out, plan, source=args.continue_from, resume=args.resume,
                         prepare_only=args.prepare_only,
                         train_per_stage=args.train_per_stage, dev_per_stage=args.dev_per_stage,
                         exclude_dev_from=tuple(args.exclude_dev_from))
    except (ValueError, FileNotFoundError, KeyError, ImportError) as error:
        parser.exit(2, f"Reasoning dataset import stopped safely: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
