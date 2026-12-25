"""Reviewed reasoning evidence and preregistration for the native V2 curriculum."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ..data.reasoning import PHASES
from ..tokenization.bpe import digest

SPEC_VERSION = "v3.0"
TEMPLATE_VERSION = "v2.5"
SPEC_SHA256 = "f35e0736b6fba14e4b7544b2bcc2d3b99ff2605dfa13d5ec3d7d59c68fee57f3"
SEPARATOR = "\n\nFinal Answer:\n"
STAGES = ("scaffold", "full", "targeted")
PHASE_KEYS = tuple(key for key, _ in PHASES)
REVIEW_METRICS = ("format", *PHASE_KEYS, "all_phases", "format_and_all_phases")
BUDGET_FIELDS = ("total_steps", "batch_size", "eval_every", "max_eval_rows", "sequence_length",
                 "learning_rate", "early_stopping_patience", "early_stopping_min_delta",
                 "max_runtime_seconds", "replay_percent")


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def _rate(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 < value <= 1


def _item_metrics(item: dict) -> dict:
    all_phases = all(item["phases"].values())
    return {"format": item["format_ok"], **item["phases"], "all_phases": all_phases,
            "format_and_all_phases": item["format_ok"] and all_phases}


def summarize_review(review: dict) -> dict:
    """Aggregate human-reviewed native responses; no score is inferred from loss or check ticks."""
    _require(isinstance(review, dict) and _named(review.get("reviewed_by")), "named reasoning reviewer required")
    _require(all(_hash(review.get(k)) for k in ("checkpoint_sha256", "probe_sha256", "capture_sha256")),
             "reasoning review requires checkpoint, probe and generation capture hashes")
    _require(review.get("split") in ("development", "sealed") and type(review.get("strict_format")) is bool,
             "invalid reasoning review split or format policy")
    items = review.get("items")
    _require(isinstance(items, list) and bool(items), "review requires item-level evidence")
    failures = {key: 0 for key in PHASE_KEYS}
    passed = {key: 0 for key in PHASE_KEYS}
    groups = {}
    seen = set()
    format_count = 0
    severe = 0
    joint = dict.fromkeys(REVIEW_METRICS[-2:], 0)
    final_only = validation_overclaims = format_without_competence = 0
    for item in items:
        _require(isinstance(item, dict) and _named(item.get("id")) and item["id"] not in seen,
                 "duplicate or invalid reasoning review item")
        seen.add(item["id"])
        scores = item.get("phases")
        evidence = item.get("evidence")
        _require(isinstance(scores, dict) and set(scores) == set(PHASE_KEYS)
                 and all(type(v) is bool for v in scores.values()), "six reviewed phase judgments required")
        _require(isinstance(evidence, dict) and set(evidence) == set(PHASE_KEYS)
                 and all(_named(v) for v in evidence.values()), "each phase judgment needs evidence")
        _require(type(item.get("format_ok")) is bool and type(item.get("validation_claimed_pass")) is bool,
                 "format and claimed validation must be recorded independently")
        _require(_named(item.get("language")) and _named(item.get("stress_case")), "missing review category")
        failed = {key for key in PHASE_KEYS if not scores[key]}
        primary = item.get("primary_failure")
        _require((primary in failed if failed else primary is None), "each competence failure needs one primary phase")
        if failed:
            failures[primary] += 1
        format_count += item["format_ok"]
        severe += item["validation_claimed_pass"] and not scores[PHASE_KEYS[-1]]
        metrics = _item_metrics(item)
        for key in joint:
            joint[key] += metrics[key]
        final_only += scores[PHASE_KEYS[-1]] and bool(failed)
        validation_overclaims += item["validation_claimed_pass"] and not scores["validation"]
        format_without_competence += item["format_ok"] and bool(failed)
        for key in PHASE_KEYS:
            passed[key] += scores[key]
        for field in ("language", "stress_case"):
            group = groups.setdefault(field + ":" + item[field], {"items": 0, **dict.fromkeys(REVIEW_METRICS, 0)})
            group["items"] += 1
            for key in REVIEW_METRICS:
                group[key] += metrics[key]
    n = len(items)
    return {"items": n, "format_accuracy": format_count / n,
            "phase_accuracy": {key: passed[key] / n for key in PHASE_KEYS},
            "primary_failures": failures, "severe_validation_failures": severe,
            "joint_accuracy": {key: count / n for key, count in joint.items()},
            "correct_final_with_failed_internal_phase": final_only,
            "format_pass_with_failed_phase": format_without_competence,
            "claimed_validation_pass_with_failed_validation": validation_overclaims,
            "categories": {name: {"items": group["items"], **{
                key: group[key] / group["items"] for key in REVIEW_METRICS
            }} for name, group in groups.items()}}


def _checked_review(review, checkpoint, probe, ids, split="development", strict=False):
    summary = summarize_review(review)
    _require(review["checkpoint_sha256"] == checkpoint and review["probe_sha256"] == probe
             and review["split"] == split and review["strict_format"] == strict
             and {x["id"] for x in review["items"]} == set(ids),
             "review does not match frozen checkpoint and probe scope")
    return summary


def compare_reviews(baseline: dict, candidate: dict) -> dict:
    """Compare identical probes and category assignments, retaining negative gains."""
    b, c = summarize_review(baseline), summarize_review(candidate)
    def keys(r):
        return {x["id"]: (x["language"], x["stress_case"]) for x in r["items"]}
    _require(baseline["probe_sha256"] == candidate["probe_sha256"] and baseline["split"] == candidate["split"]
             and baseline["strict_format"] == candidate["strict_format"]
             and baseline.get("template_version") == candidate.get("template_version")
             and keys(baseline) == keys(candidate), "baseline and candidate review scopes differ")
    # Score paired items, not merely the aggregate: equal accuracy can hide churn.
    before = {x["id"]: _item_metrics(x) for x in baseline["items"]}
    after = {x["id"]: _item_metrics(x) for x in candidate["items"]}
    transitions = {metric: dict.fromkeys(("retained_pass", "improved", "regressed", "retained_fail"), 0)
                   for metric in REVIEW_METRICS}
    labels = {(True, True): "retained_pass", (False, True): "improved",
              (True, False): "regressed", (False, False): "retained_fail"}
    for identity, old in before.items():
        for metric in REVIEW_METRICS:
            transitions[metric][labels[old[metric], after[identity][metric]]] += 1
    return {"baseline": b, "candidate": c, "paired_transitions": transitions,
            "joint_changes": {k: c["joint_accuracy"][k] - b["joint_accuracy"][k] for k in REVIEW_METRICS[-2:]},
            "format_change": c["format_accuracy"] - b["format_accuracy"],
            "phase_changes": {k: c["phase_accuracy"][k] - b["phase_accuracy"][k] for k in PHASE_KEYS},
            "category_changes": {name: {k: c["categories"][name][k] - group[k]
                                        for k in REVIEW_METRICS} for name, group in b["categories"].items()}}


def validate_training_plan(plan, options, records, training, development, origin, tokenizer, *, recovering=False):
    """Fail before hardware preflight/optimizer unless the agreed readiness evidence is bound."""
    from ..data.documents import source_digest

    _require(isinstance(plan, dict) and plan.get("schema") == "mentra-reasoning-plan-v1",
             "production reasoning requires a reviewed v3.0 reasoning plan")
    _require(plan.get("stage") in STAGES and tuple(options.stages) == ("reasoning",)
             and options.phase_balanced and not options.answer_masked and options.replay_percent == 15,
             "reasoning must be one native phase-balanced lesson with 15% rehearsal")
    _require(plan.get("specification_sha256") == SPEC_SHA256 and plan.get("specification_version") == SPEC_VERSION
             and plan.get("template_version") == TEMPLATE_VERSION and plan.get("separator") == SEPARATOR,
             "reasoning specification/template/boundary mismatch")
    _require(_named(plan.get("dataset_version")) and _named(plan.get("test_version"))
             and all(_hash(plan.get(k)) for k in ("dataset_manifest_sha256", "sealed_records_sha256", "review_audit_sha256"))
             and _named(plan.get("reviewed_by")), "dataset and independent review receipts required")
    _require(plan.get("factual_review_passed") is True and plan.get("duplicate_review_passed") is True
             and plan.get("family_review_passed") is True and plan.get("handoff_review_passed") is True,
             "factual, duplicate, problem-family and semantic handoff reviews must pass")
    _require(plan.get("tokenizer_sha256") == tokenizer.sha256 and plan.get("train_sha256") == source_digest(training)
             and plan.get("development_sha256") == source_digest(development)
             and set(plan.get("training_ids", ())) == {d["id"] for d in training}
             and set(plan.get("development_ids", ())) == {d["id"] for d in development},
             "reasoning plan source or tokenizer mismatch")
    _require(plan.get("budget") == {key: getattr(options, key) for key in BUDGET_FIELDS},
             "reasoning stopping budget differs from preregistration")
    parent = origin.get("parent") or {}
    _require(_hash(parent.get("sha256")) and plan.get("parent_checkpoint_sha256") == parent["sha256"]
             and plan.get("parent_weights_sha256") == parent.get("weights_sha256"),
             "reasoning plan must bind the accepted parent")
    _require(not any(d["split"] == "sealed" for d in records), "sealed records cannot enter reasoning training")
    family_rows = plan.get("problem_families")
    _require(isinstance(family_rows, list) and family_rows, "problem-family inventory required")
    families, inventory, content_hashes = {}, {}, {}
    for row in family_rows:
        _require(isinstance(row, dict) and _named(row.get("id")) and _named(row.get("family"))
                 and row.get("split") in ("train", "development", "sealed") and _hash(row.get("sha256")),
                 "invalid reviewed problem-family entry")
        identity, split, family = row["id"], row["split"], row["family"].strip().casefold()
        _require(identity not in inventory and families.setdefault(family, split) == split
                 and content_hashes.setdefault(row["sha256"], split) == split,
                 "problem-family or exact content leakage across splits")
        inventory[identity] = row
        if identity.startswith("MENTRA-") and identity[7:].isdigit() and 1 <= int(identity[7:]) <= 27:
            _require(split == "train", "locked seeds are training-only")
    visible = {d["id"]: (d["split"], d["sha256"]) for d in records if d["stage"] == "reasoning"}
    _require(visible == {k: (v["split"], v["sha256"]) for k, v in inventory.items() if v["split"] != "sealed"}
             and any(v["split"] == "sealed" for v in inventory.values()),
             "problem-family inventory must cover the entire visible reasoning corpus and sealed receipts")
    _require(not set(plan["development_ids"]).intersection(origin.get("retention_ids", ())),
             "current DEVELOPMENT must be distinct from prior retention probes")
    _require(_hash(plan.get("original_baseline_checkpoint_sha256")), "original baseline checkpoint must be frozen")
    if not recovering:
        previous = origin.get("protocol", {}).get("reasoning_plan") or {}
        allowed = {"scaffold": (None,), "full": ("scaffold",), "targeted": ("full", "targeted")}
        _require(previous.get("stage") in allowed[plan["stage"]], "reasoning stage prerequisite has not been accepted")
        baseline_hash = previous.get("original_baseline_checkpoint_sha256", parent["sha256"])
        _require(plan["original_baseline_checkpoint_sha256"] == baseline_hash,
                 "original reasoning baseline must be preserved across stages")
        if previous:
            _require(all(previous.get(k) == plan.get(k) for k in ("test_version", "sealed_records_sha256")),
                     "sealed test must stay frozen across the reasoning curriculum")
            old_sealed = [r for r in previous["problem_families"] if r["split"] == "sealed"]
            new_sealed = [r for r in family_rows if r["split"] == "sealed"]
            _require(sorted(old_sealed, key=lambda r: r["id"]) == sorted(new_sealed, key=lambda r: r["id"]),
                     "sealed problem-family inventory changed")
    from ..data.reasoning_schema import render_final_output
    for row in (*training, *development):
        source_template = row.get("generation_metadata", {}).get("template_version")
        _require(source_template in (None, TEMPLATE_VERSION),
                 "new lessons require reviewed v2.5 records; preserve legacy inputs separately")
        start = row["phase_spans"][0]["start_byte"]
        render_final_output(row["text"].encode()[start:].decode(), template_version=TEMPLATE_VERSION)
    _require(isinstance(plan.get("baseline"), dict) and plan["baseline"].get("template_version") == TEMPLATE_VERSION,
             "baseline review must use the v2.5 structural policy")
    _checked_review(plan.get("baseline", {}), parent["sha256"], plan["development_sha256"],
                    plan["development_ids"], strict=plan["stage"] == "scaffold")
    thresholds = plan.get("exit_thresholds")
    _require(isinstance(thresholds, dict) and set(thresholds) == {"format", *PHASE_KEYS}
             and all(_rate(x) for x in thresholds.values()), "predeclare positive format and phase exit thresholds")
    if plan["stage"] == "scaffold":
        _require(thresholds["format"] == 1, "scaffold requires complete format compliance")


def qualification_reasons(plan, qualification, checkpoint_sha256):
    """Review gate, additive to the existing independent transfer/retention requirements."""
    try:
        _require(isinstance(plan, dict) and plan.get("schema") == "mentra-reasoning-plan-v1",
                 "missing reasoning plan")
        _require(qualification.get("plan_sha256") == digest(plan), "qualification plan hash mismatch")
        review = qualification["reasoning_review"]
        if plan.get("template_version") == TEMPLATE_VERSION:
            _require(review.get("template_version") == TEMPLATE_VERSION,
                     "candidate review must use the v2.5 structural policy")
        result = _checked_review(review, checkpoint_sha256, plan["development_sha256"], plan["development_ids"],
                                 strict=plan["stage"] == "scaffold")
        comparison = compare_reviews(plan["baseline"], review)
        thresholds = plan["exit_thresholds"]
        reasons = []
        if result["format_accuracy"] < thresholds["format"]:
            reasons.append("reasoning_format_exit_failed")
        if plan["stage"] != "scaffold":
            reasons.extend("reasoning_phase_exit_failed:" + k for k in PHASE_KEYS
                           if result["phase_accuracy"][k] < thresholds[k])
            final = PHASE_KEYS[-1]
            if comparison["phase_changes"][final] < 0 or (
                    comparison["phase_changes"][final] == 0 and result["phase_accuracy"][final] < 1):
                reasons.append("reasoning_final_correctness_did_not_improve")
            if result["severe_validation_failures"]:
                reasons.append("reasoning_severe_validation_failure")
        return reasons, comparison
    except (ValueError, KeyError, TypeError, AttributeError):
        return ["missing_or_invalid_reasoning_review"], None


def _capture_review(checkpoint, records, output, *, split="development", strict=False,
                    device="cpu", template_version=TEMPLATE_VERSION):
    """Write private, native generation evidence for human review; never return traces to public APIs.

    Call with DEVELOPMENT only until all final evaluation choices have been frozen.
    A sealed run uses a different path, with the owner-controlled isolated test records.
    """
    import os

    from ..data.documents import source_digest
    from ..artifacts.checkpoints import file_sha256
    from ..artifacts.language import load, restore_model, tokenizer_from_state
    from ..inference.language import _decode, render_final_output

    _require(split in ("development", "sealed") and records
             and all(d["split"] == split and d["stage"] == "reasoning" for d in records),
             "capture requires a single independent reasoning split")
    _require(not Path(output).exists(), "review capture already exists; preserve immutable evidence")
    state = load(checkpoint)
    model, tokenizer = restore_model(state).to(device), tokenizer_from_state(state)
    forbidden = {r[1] for r in state["sources"]["receipts"] if r[2] == "train"} | {s[1] for s in tokenizer.sources}
    _require(not any(row["sha256"] in forbidden for row in records), "review probes overlap training")
    exposed = "reasoning" in state.get("curriculum_exposure", state["protocol"]["stages"])
    items = []
    for row in records:
        start = row["phase_spans"][0]["start_byte"]
        prefix = row["text"].encode()[:start].decode()
        question = prefix.removeprefix("Question:\n").strip()
        prompt = prefix + "Intent Recognition:\n" if exposed else question
        budget = model.cfg.context_size - 1 - len(tokenizer.encode(prompt))
        raw = _decode(model, tokenizer, prompt, max_new_tokens=budget, greedy=True) if budget > 0 else {
            "continuation": "", "terminated": False}
        trace = ("Intent Recognition:\n" if exposed else "") + raw["continuation"]
        final, format_ok = (None if exposed else raw["continuation"]), False
        if raw["terminated"]:
            try:
                final = render_final_output(trace, strict=strict, template_version=template_version)
                format_ok = True
            except ValueError:
                pass
        metadata = row.get("generation_metadata", {})
        items.append({"id": row["id"], "question": question, "private_trace": trace, "final_output": final,
                      "format_ok": format_ok, "language": row["language"],
                      "stress_case": metadata.get("stress_case", "legacy_unclassified")})
    report = {"checkpoint_sha256": file_sha256(checkpoint), "probe_sha256": source_digest(records),
              "split": split, "strict_format": strict, "template_version": template_version, "items": items}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return {"capture_sha256": file_sha256(path), "items": len(items), "split": split}


def review_capture(path, judgments, reviewed_by):
    """Bind human phase judgments to an immutable private capture with automatic format results."""
    capture_bytes = Path(path).read_bytes()
    raw = json.loads(capture_bytes)
    _require(isinstance(raw, dict) and isinstance(raw.get("items"), list) and raw["items"]
             and all(isinstance(x, dict) and _named(x.get("id")) for x in raw["items"]),
             "capture requires valid item identities")
    _require(len({x["id"] for x in raw["items"]}) == len(raw["items"]),
             "capture contains duplicate item identities")
    _require(isinstance(judgments, list) and all(isinstance(x, dict) and _named(x.get("id"))
                                                for x in judgments), "invalid review judgment identities")
    by_id = {item["id"]: item for item in judgments}
    _require(len(by_id) == len(judgments) and set(by_id) == {x["id"] for x in raw["items"]},
             "review judgments must cover every captured item exactly once")
    result = {k: raw[k] for k in ("checkpoint_sha256", "probe_sha256", "split", "strict_format")}
    if "template_version" in raw:
        result["template_version"] = raw["template_version"]
    result.update(reviewed_by=reviewed_by, capture_sha256=hashlib.sha256(capture_bytes).hexdigest(), items=[
        {**{k: by_id[x["id"]].get(k) for k in ("phases", "evidence", "primary_failure", "validation_claimed_pass")},
         **{k: x[k] for k in ("id", "format_ok", "language", "stress_case")}} for x in raw["items"]])
    summarize_review(result)
    return result


def capture_review(checkpoint, records, output, *, strict=False, device="cpu"):
    """Capture independent DEVELOPMENT native responses, without running any optimizer."""
    return _capture_review(checkpoint, records, output, strict=strict, device=device)


def capture_final_comparison(ledger, baseline_checkpoint, records, output, freeze, *, device="cpu"):
    """Capture the original baseline and accepted final candidate once against the sealed inventory.

    Only a named evaluator's frozen receipt and the accepted full/targeted checkpoint permit this path.
    Neither capture returns raw trace text to the caller or modifies the ledger.
    """
    from ..artifacts.checkpoints import file_sha256
    from ..artifacts.language import load
    from ..curriculum.planner import accepted
    from ..data.documents import source_digest

    candidate = accepted(ledger)
    state = load(candidate["checkpoint"], expected_sha256=candidate["checkpoint_sha256"])
    plan = state["protocol"].get("reasoning_plan") or {}
    _require(plan.get("stage") in ("full", "targeted") and candidate.get("reasoning_comparison"),
             "sealed comparison requires accepted full reasoning qualification")
    base_hash = file_sha256(baseline_checkpoint)
    _require(isinstance(freeze, dict) and freeze == {"reviewed_by": freeze.get("reviewed_by"),
                        "candidate_checkpoint_sha256": candidate["checkpoint_sha256"],
                        "baseline_checkpoint_sha256": base_hash,
                        "plan_sha256": digest(plan), "sealed_records_sha256": source_digest(records),
                        "test_version": plan["test_version"]} and _named(freeze["reviewed_by"])
             and base_hash == plan["original_baseline_checkpoint_sha256"]
             and source_digest(records) == plan["sealed_records_sha256"],
             "final evaluation freeze does not match the accepted candidate, baseline and sealed dataset")
    actual = {row["id"]: row["sha256"] for row in records if row["split"] == "sealed"}
    required = {row["id"]: row["sha256"] for row in plan["problem_families"] if row["split"] == "sealed"}
    _require(actual == required and len(records) == len(actual), "sealed inventory differs from reviewed plan")
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    return {"baseline": _capture_review(baseline_checkpoint, records, directory / "baseline-private.json",
                                        split="sealed", device=device,
                                        template_version=TEMPLATE_VERSION if plan.get("template_version") == TEMPLATE_VERSION else None),
            "candidate": _capture_review(candidate["checkpoint"], records, directory / "candidate-private.json",
                                         split="sealed", device=device,
                                        template_version=TEMPLATE_VERSION if plan.get("template_version") == TEMPLATE_VERSION else None),
            "selection_authority": False}
