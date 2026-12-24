"""Loss-trend diagnosis and bounded autonomous learning control."""
from __future__ import annotations

import math
from pathlib import Path

from ..data.reasoning import PHASES

_SCOPE_FIELDS = ("source_sha256", "rows", "tokens", "scope")


def _scope_status(history, split):
    """Compare recorded deterministic sample receipts; old histories may lack them."""
    samples = [row[split] for row in history]
    if any(len({str(sample[key]) for sample in samples if key in sample}) > 1 for key in _SCOPE_FIELDS):
        return "changed"
    return "matched_receipts" if all(all(key in sample for key in _SCOPE_FIELDS) for sample in samples) else "unverified"


def _phase_trends(history, scope):
    result = {}
    for split in ("train", "development"):
        if scope[split] != "matched_receipts":
            continue
        initial, latest = (history[i][split].get("phase_losses", {}) for i in (0, -1))
        if not isinstance(initial, dict) or not isinstance(latest, dict):
            continue
        for key, _ in PHASES:
            a, b = initial.get(key), latest.get(key)
            if all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (a, b)):
                result.setdefault(key, {})[split] = {"initial": a, "latest": b, "change": b - a}
    return result

def diagnose_learning(history: list[dict], min_delta: float = 0.001) -> dict:
    """Classify observable loss trends and identify weak sampled reasoning phases/domains."""
    if len(history) < 2:
        return {"status": "insufficient_evidence", "next_lesson_recommendation": "collect_more_evaluations"}
    try:
        train = [float(row["train"]["loss"]) for row in history]
        development = [float(row["development"]["loss"]) for row in history]
    except (KeyError, TypeError, ValueError):
        return {"status": "invalid_metrics", "next_lesson_recommendation": "inspect_evaluation_records"}
    if any(not math.isfinite(value) for value in train + development):
        return {"status": "invalid_metrics", "next_lesson_recommendation": "stop_and_inspect_nonfinite_metrics"}
    scope = {split: _scope_status(history, split) for split in ("train", "development")}
    if "changed" in scope.values():
        return {"status": "invalid_metrics", "sample_scope": scope,
                "next_lesson_recommendation": "inspect_changed_evaluation_sample"}
    train_up = train[-1] < train[0] - min_delta
    dev_up = development[-1] < development[0] - min_delta
    recent = list(zip(train[-3:], development[-3:]))
    overfit = len(recent) == 3 and all(
        recent[i][0] < recent[i - 1][0] - min_delta
        and recent[i][1] > recent[i - 1][1] + min_delta for i in (1, 2)
    )
    unstable = len(recent) == 3 and all(
        recent[i][0] > recent[i - 1][0] + min_delta
        and recent[i][1] > recent[i - 1][1] + min_delta for i in (1, 2)
    )
    if overfit:
        status, next_step = "overfitting", "review_training_diversity_and_select_best_checkpoint"
    elif unstable:
        status, next_step = "unstable_learning", "stop_and_review_optimization_and_data"
    elif not train_up and not dev_up:
        status, next_step = "underfitting_suspected", "inspect_data_alignment_and_optimization"
    elif train_up and not dev_up:
        status, next_step = "overfitting_risk", "apply_bounded_rate_adjustment_and_reassess"
    elif train_up and dev_up:
        status, next_step = "effective_learning_signal", "qualify_transfer_and_retention"
    else:
        status, next_step = "mixed_progress", "inspect_phase_and_domain_diagnostics"
    latest = history[-1]
    phase_values = latest.get("development", {}).get("phase_losses", {})
    phase_rank = sorted(
        ({"phase": key, "loss": value} for key, value in phase_values.items()
         if isinstance(value, (int, float)) and math.isfinite(value)),
        key=lambda item: item["loss"], reverse=True,
    )
    domain_values = latest.get("domain_metrics", {}).get("development", {})
    domain_rank = sorted(
        ({"domain": key, "loss": value["loss"], "rows": value["rows"]}
         for key, value in domain_values.items()
         if isinstance(value, dict) and isinstance(value.get("loss"), (int, float))
         and math.isfinite(value["loss"]) and value.get("rows", 0) >= 2),
        key=lambda item: item["loss"], reverse=True,
    )
    return {
        "status": status,
        "training_loss": {"initial": train[0], "latest": train[-1], "improved": train_up},
        "development_loss": {"initial": development[0], "latest": development[-1], "improved": dev_up},
        "sample_scope": scope,
        "phase_loss_trends": _phase_trends(history, scope),
        "overfitting_pattern_detected": overfit,
        "instability_pattern_detected": unstable,
        "weakest_phases_by_development_loss": phase_rank,
        "weakest_sampled_domains_by_development_loss": domain_rank,
        "next_lesson_targets": {
            "weakest_phase": phase_rank[0] if phase_rank else None,
            "weakest_sampled_domain": domain_rank[0] if domain_rank else None,
        },
        "next_lesson_recommendation": next_step,
        "interpretation_limit": "loss trends diagnose training behaviour; they do not prove reasoning mastery",
    }


def initial_learning_control(history: list[dict], saved: dict | None, min_delta: float) -> dict:
    """Restore controller counters exactly, or initialize them for a fresh/legacy run."""
    if isinstance(saved, dict) and saved.get("learning_control") is not None:
        control = saved["learning_control"]
        required = {"best_development_loss", "best_step", "best_checkpoint", "patience_count",
                    "learning_rate_scale", "learning_rate_reductions", "actions", "last_action", "min_delta"}
        if not isinstance(control, dict) or not required.issubset(control):
            raise ValueError("malformed persisted learning-controller state")
        best_step, patience, reductions = (
            control["best_step"], control["patience_count"], control["learning_rate_reductions"])
        scale, delta, best_loss = (
            control["learning_rate_scale"], control["min_delta"], control["best_development_loss"])
        if (type(best_step) is not int or best_step < 0 or type(patience) is not int or patience < 0
                or type(reductions) is not int or not 0 <= reductions <= 2
                or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 0 < scale <= 1
                or not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta < 0
                or not isinstance(best_loss, (int, float))
                or (best_step > 0 and not math.isfinite(best_loss))
                or (best_step == 0 and best_loss != float("inf"))
                or not isinstance(control["actions"], list)
                or not isinstance(control["last_action"], str)):
            raise ValueError("invalid persisted learning-controller counters or metrics")
        if scale != 0.5 ** reductions or delta != min_delta:
            raise ValueError("persisted learning-rate scale or stopping threshold mismatch")
        if best_step:
            matches = [row for row in history if row.get("step") == best_step]
            if len(matches) != 1 or matches[0]["development"]["loss"] != best_loss:
                raise ValueError("persisted best step/loss does not match evaluation history")
        # Older historical metadata lacks a separate patience reference. Exact
        # same-run recovery is additionally guarded by the engine fingerprint.
        reference = control.get("patience_reference_loss", best_loss)
        if (type(reference) not in (int, float)
                or (best_step == 0 and reference != float("inf"))
                or (best_step > 0 and (not math.isfinite(reference) or reference < best_loss
                    or not any(row.get("step", 0) > 0 and row["development"]["loss"] == reference
                               for row in history)))):
            raise ValueError("persisted patience reference does not match evaluation history")
        if control["actions"] and "patience_reference_loss" in control["actions"][-1]:
            if control["actions"][-1]["patience_reference_loss"] != reference:
                raise ValueError("persisted patience reference does not match action history")
        expected_name = f"step-{best_step:08d}.pt" if best_step else None
        if control["best_checkpoint"] != expected_name:
            raise ValueError("persisted best-step pointer does not match controller step")
        return {**control, "patience_reference_loss": reference, "actions": list(control["actions"])}
    evaluated = [row for row in history if int(row["step"]) > 0]
    if not evaluated:
        return {
            "best_development_loss": float("inf"), "patience_reference_loss": float("inf"),
            "best_step": 0, "best_checkpoint": None,
            "patience_count": 0, "learning_rate_scale": 1.0, "learning_rate_reductions": 0,
            "actions": [], "last_action": "initialized", "min_delta": min_delta,
        }
    best = min(evaluated, key=lambda row: float(row["development"]["loss"]))
    best_index = history.index(best)
    return {
        "best_development_loss": float(best["development"]["loss"]),
        "patience_reference_loss": float(best["development"]["loss"]),
        "best_step": int(best["step"]),
        "best_checkpoint": f"step-{int(best['step']):08d}.pt",
        "patience_count": sum(int(row["step"]) > int(best["step"]) for row in history[best_index + 1:]),
        "learning_rate_scale": 1.0, "learning_rate_reductions": 0,
        "actions": [], "last_action": "restored_from_history", "min_delta": min_delta,
    }


def prepare_learning_control(history: list[dict], saved: dict | None, options,
                             output: str | Path, start: int, stop_after: int | None,
                             resume_from: str | Path | None = None) -> tuple[dict, int]:
    """Restore controller state and retain the original best-checkpoint location across output dirs."""
    control = initial_learning_control(history, saved, options.early_stopping_min_delta)
    name = control.get("best_checkpoint")
    saved_path = control.get("best_checkpoint_path")
    if saved_path and Path(saved_path).name != name:
        raise ValueError("persisted best-checkpoint path does not match its step pointer")
    candidates = [Path(saved_path)] if saved_path else []
    if name:
        if Path(name).name != name:
            raise ValueError("best-evaluation checkpoint pointer escapes its run directory")
        candidates.extend([Path(output) / name])
        if resume_from is not None:
            candidates.append(Path(resume_from).parent / name)
        best_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if best_path is None:
            raise ValueError("best-evaluation checkpoint is missing; recovery cannot select safely")
        control["best_checkpoint_path"] = str(best_path.resolve())
    stop = start if saved and saved.get("early_stopped") else (stop_after or options.total_steps)
    if start >= stop and not (saved and (
        saved.get("early_stopped") is True or start >= options.total_steps
    )):
        raise ValueError("no remaining optimizer steps in requested run")
    return control, stop


def update_learning_control(history: list[dict], control: dict, *, step: int,
                            patience: int, min_delta: float) -> tuple[dict, dict, str]:
    """Apply limited corrective actions and preserve every decision for exact recovery."""
    diagnosis = diagnose_learning(history, min_delta)
    try:
        dev_loss = float(history[-1]["development"]["loss"])
    except (KeyError, IndexError, TypeError, ValueError):
        dev_loss = float("nan")
    if not math.isfinite(dev_loss):
        diagnosis = {"status": "invalid_metrics", "next_lesson_recommendation": "stop_and_inspect_nonfinite_metrics"}
    valid = diagnosis["status"] != "invalid_metrics"
    previous_best = float(control["best_development_loss"])
    best_updated = valid and dev_loss < previous_best
    # Retain every absolute best for checkpoint selection; reset stopping
    # patience only when cumulative progress since the reference is meaningful.
    reference = float(control.get("patience_reference_loss", previous_best))
    significant_improvement = valid and dev_loss < reference - min_delta
    control["patience_reference_loss"] = dev_loss if significant_improvement else reference
    if best_updated:
        control.update(best_development_loss=dev_loss, best_step=step,
                       best_checkpoint=f"step-{step:08d}.pt")
    control["patience_count"] = 0 if significant_improvement else control["patience_count"] + 1
    if diagnosis["status"] == "invalid_metrics":
        action = "stop_invalid_metrics"
    elif diagnosis["status"] in {"overfitting", "unstable_learning"}:
        action = "stop_overfitting" if diagnosis["status"] == "overfitting" else "stop_unstable"
    elif control["patience_count"] >= patience:
        if diagnosis["status"] == "underfitting_suspected":
            action = "stop_underfitting"
        elif control["learning_rate_reductions"] < 2:
            control["learning_rate_scale"] *= 0.5
            control["learning_rate_reductions"] += 1
            control["patience_count"] = 0
            control["patience_reference_loss"] = control["best_development_loss"]
            action = "reduce_learning_rate"
        else:
            action = "stop_plateau"
    else:
        action = "continue"
    control["last_action"] = action
    control["actions"].append({
        "step": step, "action": action, "development_improved": significant_improvement,
        "best_checkpoint_updated": best_updated, "patience_count": control["patience_count"],
        "learning_rate_scale": control["learning_rate_scale"], "diagnosis": diagnosis["status"],
        "patience_reference_loss": control["patience_reference_loss"],
    })
    return control, diagnosis, action


def validate_selected_checkpoint(latest: dict, selected: dict, history: list[dict], control: dict) -> None:
    """Bind a selected trained state to its latest immutable run and measured best step."""
    step = control["best_step"]
    if type(step) is not int or not 1 <= step <= latest["step"] or selected["step"] != step:
        raise ValueError("selected checkpoint step does not match the best trained evaluation")
    if selected.get("candidate_selected"):
        raise ValueError("best evaluation must refer to an immutable run step")
    identity = ("config", "protocol", "sources", "parent", "lesson_id", "tokenizer_sha256",
                "initial_weights_sha256", "engine_fingerprint")
    if any(key not in latest or key not in selected or latest[key] != selected[key] for key in identity):
        raise ValueError("selected checkpoint does not belong to the same lesson run")
    prefix = [row for row in history if row["step"] <= step]
    if (latest["loss_history"] != history or not prefix or prefix[-1]["step"] != step
            or selected["loss_history"] != prefix
            or prefix[-1]["development"]["loss"] != control["best_development_loss"]):
        raise ValueError("selected checkpoint evaluation history differs from measured best step")
    expected = control.get("best_weights_sha256")
    if (not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected)
            or selected["weights_sha256"] != expected):
        raise ValueError("selected checkpoint weights differ from recorded best weights")


def validate_replay_receipt(state: dict, *, require_exposure: bool = False, allow_root: bool = False) -> None:
    """Check exact cumulative rehearsal accounting; no sampling or weight changes."""
    if allow_root and not state.get("replay_ids") and (state.get("parent") is None
                                                        or state.get("config", {}).get("profile") == "smoke"):
        return
    protocol = state["protocol"]
    if any(type(v) is not int or v != 15 for v in (protocol.get("replay_percent"), state.get("replay_policy_percent"))):
        raise ValueError("continuation requires the fixed 15% replay policy")
    unit = state.get("replay_unit")
    if unit not in ("examples", "rows", "tokens"):
        raise ValueError("missing or invalid replay accounting unit")
    if (unit == "rows" and not protocol.get("answer_masked") or
            unit == "tokens" and (protocol.get("answer_masked") or protocol.get("phase_balanced")) or
            protocol.get("phase_balanced") and unit != "examples"):
        raise ValueError("replay unit disagrees with the declared training objective")
    step, batch, length = state["step"], protocol["batch_size"], protocol["sequence_length"]
    old, new = state.get("replay_presented"), state.get("new_presented")
    if any(type(v) is not int or v < 0 for v in (step, batch, length, old, new)) or batch < 1 or length < 2:
        raise ValueError("invalid replay counters or presentation budget")
    total = step * batch * (length if unit == "tokens" else 1)
    if old != total * 15 // 100 or old + new != total:
        raise ValueError("replay accounting mismatch")
    if require_exposure and old == 0:
        raise ValueError("candidate has not presented any prior-lesson replay")


def build_learning_report(history: list[dict], control: dict, *, steps: int,
                          selected_step: int, completed: bool, early_stopped: bool) -> dict:
    diagnosis = diagnose_learning(history, float(control.get("min_delta", 0.001)))
    return {
        "schema": "mentra-autonomous-learning-report-v1",
        "status": "candidate_complete" if completed else "training_incomplete",
        "training_steps_completed": steps, "selected_checkpoint_step": selected_step,
        "early_stopped": early_stopped, "best_development_loss": control["best_development_loss"],
        "learning_rate_scale": control["learning_rate_scale"],
        "learning_rate_reductions": control["learning_rate_reductions"],
        "diagnosis": diagnosis, "controller_actions": control["actions"],
        "next_lesson_recommendation": diagnosis["next_lesson_recommendation"],
        "qualification_required": True,
        "qualification_note": "independent transfer and prior-skill retention qualification remain mandatory",
    }
