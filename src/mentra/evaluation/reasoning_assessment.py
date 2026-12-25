"""Read-only native challenge capture, independently scored paired diagnostics."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .reasoning_probes import (PAIR_KEYS, ROLES, file_hash, hash_valid, load_manifest, normalized,
                              oracle, read_pinned, source_audit, write_private)
from ..data.reasoning import PHASES
from ..data.reasoning_schema import render_final_output

HANDOFFS = ("task_to_knowledge", "knowledge_to_reasoning", "reasoning_to_comparison",
            "comparison_to_validation", "validation_to_final")
CAPTURE_SCHEMA = "mentra-reasoning-challenge-capture-v1"
SCORE_POLICY = "strict-whole-answer-and-verdict-v1"
STATUSES = ("ok", "context_exhausted", "unterminated", "format_rejected")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _answer(domain, value):
    """No substring matching or recovery of an answer from rejected private text."""
    value = normalized(value).removesuffix(".").strip()
    if value == "unknown":
        return value
    if domain == "arithmetic":
        return str(int(value)) if re.fullmatch(r"[+-]?[0-9]{1,20}", value) else None
    if domain == "ordering":
        return value if value in ("yes", "no") else None
    return value if re.fullmatch("[a-z]{1,20}", value) else None


def score_item(row, observed) -> dict:
    expected = oracle(row["domain"], row["facts"])
    verdict = None
    answer = None
    expected_verdict = None if row["proposed"] is None else (
        "correct" if row["proposed"] == expected else "incorrect")
    if observed["status"] == "ok":
        final = observed["final_output"]
        if expected_verdict is not None:
            match = re.fullmatch(r"\s*(correct|incorrect)\s*:\s*(.+?)\s*", final, re.I)
            if match:
                verdict, result = match.groups()
                verdict = verdict.casefold()
                answer = _answer(row["domain"], result)
        else:
            answer = _answer(row["domain"], final)
    response_parsed = answer is not None
    answer_correct = answer == expected
    verdict_correct = None if expected_verdict is None else verdict == expected_verdict
    return {"id": row["id"], "group": row["group"], "role": row["role"], "domain": row["domain"],
            "response_parsed": response_parsed, "answer_correct": answer_correct,
            "verdict_correct": verdict_correct, "correct": answer_correct and verdict_correct is not False,
            "status": observed["status"], "generation_budget": observed["generation_budget"],
            "generated_tokens": observed["generated_tokens"]}


def _read_visible_sources(paths):
    """Explicit inputs only; never recurse into a directory or open a sealed archive."""
    records = []
    for path in paths:
        _require(Path(path).is_file() and Path(path).suffix.lower() == ".jsonl",
                 "provide explicit visible native JSONL source files")
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    _require(isinstance(row, dict) and row.get("split") in ("train", "development"),
                             "a source file is not exclusively visible TRAIN/DEVELOPMENT")
                    records.append(row)
    return records


def decode_item(model, tokenizer, question, decode, *, max_new_tokens, reasoning_exposed, template_version):
    prefix = (f"Question:\n{question}\n\n{PHASES[0][1]}:\n" if reasoning_exposed else question)
    available = model.cfg.context_size - 1 - len(tokenizer.encode(prefix))
    budget = max(0, min(available, max_new_tokens))
    if not budget:
        return {"status": "context_exhausted", "final_output": None, "private_trace": "",
                "terminated": False, "generation_budget": 0, "generated_tokens": 0}
    raw = decode(model, tokenizer, prefix, max_new_tokens=budget, greedy=True)
    trace = (f"{PHASES[0][1]}:\n" if reasoning_exposed else "") + raw["continuation"]
    status, final = "ok", None
    if not raw["terminated"]:
        status = "unterminated"
    elif reasoning_exposed:
        try:
            final = render_final_output(trace, template_version=template_version)
        except ValueError:
            status = "format_rejected"
    else:
        final = raw["continuation"]
    return {"status": status, "final_output": final, "private_trace": trace,
            "terminated": raw["terminated"], "generation_budget": budget,
            "generated_tokens": len(raw["token_ids"])}


def capture(checkpoint, checkpoint_sha256, manifest_path, manifest_sha256, source_paths, output,
            *, max_new_tokens=2048, device="cpu") -> dict:
    """Invoke the existing decoder only, with exact checkpoint/source and private result receipts."""
    import torch

    from ..artifacts.language import load, restore_model, tokenizer_from_state, stable_weights_digest
    from ..inference.language import _decode

    _require(type(max_new_tokens) is int and 1 <= max_new_tokens <= 8192, "invalid generation cap")
    _require(hash_valid(checkpoint_sha256) and not Path(output).exists(), "freeze checkpoint and use new output")
    manifest = load_manifest(manifest_path, manifest_sha256)
    state = load(checkpoint, expected_sha256=checkpoint_sha256)
    tokenizer = tokenizer_from_state(state)
    records = _read_visible_sources(source_paths)
    audit = source_audit(manifest, records, state["sources"]["receipts"], tokenizer.sources, tokenizer.vocabulary)
    model = restore_model(state)  # validates legacy checkpoint weight hash on CPU
    before = stable_weights_digest(model.state_dict())
    model.to(device)
    exposed = getattr(model, "_mentra_reasoning_exposed", False)
    version = getattr(model, "_mentra_reasoning_template_version", None)
    items = [{"id": row["id"], **decode_item(model, tokenizer, row["prompt"], _decode,
                                            max_new_tokens=max_new_tokens, reasoning_exposed=exposed,
                                            template_version=version)} for row in manifest["items"]]
    _require(stable_weights_digest(model.state_dict()) == before and file_hash(checkpoint) == checkpoint_sha256,
             "assessment changed weights or checkpoint")
    receipt = {"schema": CAPTURE_SCHEMA, "scope": manifest["scope"], "manifest_sha256": manifest_sha256,
               "checkpoint_sha256": checkpoint_sha256, "weights_sha256": state["weights_sha256"],
               "stable_weights_sha256": before,
               "tokenizer_sha256": tokenizer.sha256, "source_audit": audit, "selection_authority": False,
               "policy": {"greedy": True, "max_new_tokens": max_new_tokens, "score": SCORE_POLICY,
                          "device": str(device), "torch_version": str(torch.__version__)},
               "reasoning_exposed": exposed, "template_version": version, "items": items}
    sha = write_private(output, receipt)
    return {"capture_sha256": sha, **summarize(manifest, manifest_sha256, receipt)}


def _validated_capture(manifest, manifest_sha256, receipt):
    _require(isinstance(receipt, dict) and receipt.get("schema") == CAPTURE_SCHEMA
             and receipt.get("scope") == manifest["scope"] and receipt.get("manifest_sha256") == manifest_sha256
             and receipt.get("selection_authority") is False
             and all(hash_valid(receipt.get(k)) for k in ("checkpoint_sha256", "weights_sha256",
                                                        "stable_weights_sha256", "tokenizer_sha256")),
             "capture scope or receipt mismatch")
    audit = receipt.get("source_audit", {})
    _require(audit.get("exact_normalized_overlap") is False and hash_valid(audit.get("source_scope_sha256"))
             and audit.get("semantic_family_review") == "not_certified"
             and all(type(audit.get(k)) is int and audit[k] > 0 for k in
                     ("visible_documents", "checkpoint_receipts", "tokenizer_receipts")), "source audit missing")
    policy = receipt.get("policy", {})
    cap = policy.get("max_new_tokens")
    _require(policy.get("greedy") is True and policy.get("score") == SCORE_POLICY
             and isinstance(policy.get("device"), str) and bool(policy["device"])
             and isinstance(policy.get("torch_version"), str) and bool(policy["torch_version"])
             and type(cap) is int and 1 <= cap <= 8192 and type(receipt.get("reasoning_exposed")) is bool
             and receipt.get("template_version") in (None, "v2.4", "v2.5"), "invalid generation or scoring policy")
    items = receipt.get("items")
    _require(isinstance(items, list) and all(isinstance(i, dict) and isinstance(i.get("id"), str)
             for i in items), "invalid capture items")
    actual = {i["id"]: i for i in items}
    _require(len(actual) == len(items) and set(actual) == {r["id"] for r in manifest["items"]},
             "capture must contain each challenge exactly once")
    for item in items:
        status, budget, count = item.get("status"), item.get("generation_budget"), item.get("generated_tokens")
        _require(status in STATUSES and type(budget) is int and type(count) is int and 0 <= count <= budget <= cap
                 and type(item.get("terminated")) is bool and isinstance(item.get("private_trace"), str)
                 and (item["terminated"] == (status in ("ok", "format_rejected")))
                 and (status == "context_exhausted") == (budget == 0)
                 and (status != "unterminated" or count == budget)
                 and (status not in ("ok", "format_rejected") or count > 0),
                 "invalid native generation receipt")
        if status == "ok":
            _require(isinstance(item.get("final_output"), str), "accepted output missing")
            final = (render_final_output(item["private_trace"], template_version=receipt.get("template_version"))
                     if receipt["reasoning_exposed"] else item["private_trace"])
            _require(final == item["final_output"], "capture final does not match native trace")
        else:
            _require(item.get("final_output") is None, "failed generation cannot expose an answer")
            if status == "format_rejected":
                _require(receipt["reasoning_exposed"], "raw response cannot fail six-phase format")
                try:
                    render_final_output(item["private_trace"], template_version=receipt.get("template_version"))
                except ValueError:
                    pass
                else:
                    raise ValueError("format-rejected trace is structurally valid")
    return actual


def summarize(manifest, manifest_sha256, receipt) -> dict:
    """Compute metrics from immutable generation results, not self-reported correctness."""
    observed = _validated_capture(manifest, manifest_sha256, receipt)
    rows = [score_item(r, observed[r["id"]]) for r in manifest["items"]]
    by_group = defaultdict(dict)
    for row in rows:
        by_group[row["group"]][row["role"]] = row["correct"]
    groups = {}
    for group, r in by_group.items():
        _require(set(r) == set(ROLES), "challenge group is incomplete")
        groups[group] = {"premise_change": r["base"] and r["changed"],
                         "irrelevant_invariance": r["base"] and r["irrelevant"],
                         "compositional_transfer": r["base"] and r["transfer"],
                         "missing_information": r["base"] and r["missing"],
                         "verification": r["verify_correct"] and r["verify_wrong"],
                         "all_roles": all(r.values())}
    def rates(subset):
        return {"items": len(subset), "accuracy": sum(r["correct"] for r in subset) / len(subset),
                "parse_rate": sum(r["response_parsed"] for r in subset) / len(subset),
                "answer_accuracy": sum(r["answer_correct"] for r in subset) / len(subset)}
    verification = [r for r in rows if r["verdict_correct"] is not None]
    return {"schema": "mentra-reasoning-challenge-summary-v1", "scope": receipt["scope"],
            "selection_authority": False, "manifest_sha256": manifest_sha256,
            "checkpoint_sha256": receipt["checkpoint_sha256"], "weights_sha256": receipt["weights_sha256"],
            "tokenizer_sha256": receipt["tokenizer_sha256"], "policy": receipt["policy"],
            "source_audit": receipt["source_audit"], "overall": rates(rows),
            "roles": {role: rates([r for r in rows if r["role"] == role]) for role in ROLES},
            "domains": {domain: rates([r for r in rows if r["domain"] == domain])
                        for domain in sorted({r["domain"] for r in rows})},
            "paired": {key: {"passed": sum(r[key] for r in groups.values()), "groups": len(groups),
                             "accuracy": sum(r[key] for r in groups.values()) / len(groups)} for key in PAIR_KEYS},
            "verification_verdict_accuracy": sum(r["verdict_correct"] for r in verification) / len(verification),
            "statuses": {status: sum(r["status"] == status for r in rows) for status in STATUSES},
            "groups": groups, "items": rows}


def compare(manifest_path, manifest_sha256, baseline_path, baseline_sha256, candidate_path, candidate_sha256):
    manifest = load_manifest(manifest_path, manifest_sha256)
    baseline = summarize(manifest, manifest_sha256, read_pinned(baseline_path, baseline_sha256))
    candidate = summarize(manifest, manifest_sha256, read_pinned(candidate_path, candidate_sha256))
    _require(baseline["policy"] == candidate["policy"] and baseline["tokenizer_sha256"] == candidate["tokenizer_sha256"],
             "comparison requires identical generation policy and frozen tokenizer")
    transition = {(True, True): "retained_pass", (False, True): "improved",
                  (True, False): "regressed", (False, False): "retained_fail"}

    def counts(before, after):
        result = dict.fromkeys(transition.values(), 0)
        for identity, previous in before.items():
            result[transition[previous, after[identity]]] += 1
        return result

    before, after = ({r["id"]: r for r in s["items"]} for s in (baseline, candidate))
    return {"scope": "development_diagnostic_only", "selection_authority": False,
            "baseline_capture_sha256": baseline_sha256, "candidate_capture_sha256": candidate_sha256,
            "baseline": baseline, "candidate": candidate,
            "item_transitions": counts({k: r["correct"] for k, r in before.items()},
                                       {k: r["correct"] for k, r in after.items()}),
            "pair_transitions": {key: counts({g: r[key] for g, r in baseline["groups"].items()},
                                             {g: r[key] for g, r in candidate["groups"].items()})
                                 for key in PAIR_KEYS},
            "different_effective_generation_budgets": sum(before[k]["generation_budget"] !=
                                                          after[k]["generation_budget"] for k in before)}


def review_handoffs(manifest_path, manifest_sha256, capture_path, capture_sha256, judgments_path, output):
    """Independent human evidence for the five connections; no keyword-based semantic pass."""
    manifest = load_manifest(manifest_path, manifest_sha256)
    receipt = read_pinned(capture_path, capture_sha256)
    observed = _validated_capture(manifest, manifest_sha256, receipt)
    _require(receipt["reasoning_exposed"], "handoff review requires a reasoning-exposed checkpoint")
    judgments = json.loads(Path(judgments_path).read_bytes())
    _require(isinstance(judgments, dict) and isinstance(judgments.get("reviewed_by"), str)
             and judgments["reviewed_by"].strip() and judgments.get("capture_sha256") == capture_sha256
             and isinstance(judgments.get("items"), list), "named reviewer and exact capture hash required")
    items = judgments["items"]
    _require(all(isinstance(i, dict) and isinstance(i.get("id"), str) for i in items),
             "invalid handoff judgment")
    by_id = {i["id"]: i for i in items}
    _require(len(by_id) == len(items) and set(by_id) == set(observed), "review must cover every item exactly once")
    for identity, item in by_id.items():
        passed, evidence = item.get("passed"), item.get("evidence")
        _require(isinstance(passed, dict) and set(passed) == set(HANDOFFS)
                 and all(type(x) is bool for x in passed.values())
                 and isinstance(evidence, dict) and set(evidence) == set(HANDOFFS)
                 and all(isinstance(x, str) and x.strip() for x in evidence.values()),
                 "each handoff requires a boolean judgment and evidence")
        _require(observed[identity]["status"] == "ok" or not any(passed.values()),
                 "malformed or incomplete trajectory cannot receive a full structural handoff pass")
    result = {"schema": "mentra-reasoning-handoff-review-v1", "scope": "development_diagnostic_only",
              "selection_authority": False, "manifest_sha256": manifest_sha256,
              "capture_sha256": capture_sha256, "checkpoint_sha256": receipt["checkpoint_sha256"],
              "reviewed_by": judgments["reviewed_by"], "items": items}
    sha = write_private(output, result)
    return {"review_sha256": sha, "items": len(items), "selection_authority": False,
            "per_handoff": {key: sum(i["passed"][key] for i in items) / len(items) for key in HANDOFFS},
            "all_five": sum(all(i["passed"].values()) for i in items) / len(items)}
