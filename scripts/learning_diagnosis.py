"""Read-only learning diagnosis: known vs fresh vs unseen, per lesson.

Adds a diagnosis/reporting layer on top of the existing native exam scoring.
It never trains, never introduces a second model, and never lets an evaluation
example become a training example. Outputs a machine-readable record and a
plain-language summary.

Usage: python scripts/learning_diagnosis.py
"""
from __future__ import annotations

import json
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state

from foundation_finish import SKILL_ORDER, build_skill
from kicd_stage_qualified import exam

TOKENIZER = Path("runs/fresh-academy-v2/tokenizer.json")
ROOT = Path("output/foundation-complete")
SAMPLE = 150  # bounded for local CPU; deterministic (first N sorted records)


def diagnose(seen: float, fresh: float, unseen: float, retained: bool) -> tuple[str, str]:
    if not retained:
        return "retention_failure", "Prior knowledge regressed; reinforce earlier lessons before advancing."
    if seen >= 0.70 and fresh >= 0.70 and unseen >= 0.70:
        return "learning_stable", "Operation is learned and generalizes; ready to progress."
    if seen < 0.50 and fresh < 0.50:
        return "knowledge_failure", "The operation is not learned even on familiar inputs; reteach the rule."
    if seen >= 0.70 and unseen < 0.50:
        return "generalization_failure", "Memorized familiar cases; teach more varied combinations."
    return "partial_learning", "Below bar with mixed signals; more practice and varied contrasts needed."


def main() -> None:
    records = []
    for skill in SKILL_ORDER:
        result_path = ROOT / skill / "result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("ledger_status") != "accepted_development":
            continue
        checkpoint = result["checkpoint"]
        state = load(checkpoint)
        model, model_tok = restore_model(state), tokenizer_from_state(state)

        seed = 2000 + SKILL_ORDER.index(skill)
        tr, dv = build_skill(skill, 2500, 400, seed)
        fresh_tr, _ = build_skill(skill, 2500, 400, seed + 10000)
        tr_sample = sorted(tr, key=lambda r: r["id"])[:SAMPLE]
        fresh_sample = sorted(fresh_tr, key=lambda r: r["id"])[:SAMPLE]
        unseen_sample = sorted(dv, key=lambda r: r["id"])[:SAMPLE]

        seen = exam(model, model_tok, tr_sample)["exact_accuracy"]
        fresh = exam(model, model_tok, fresh_sample)["exact_accuracy"]
        unseen = exam(model, model_tok, unseen_sample)["exact_accuracy"]

        # Retention: compare the last ledger decision's before/after losses.
        retained = True
        for decision in sorted((ROOT / "ledger").glob("decision-*.json"), reverse=True):
            d = json.loads(decision.read_text(encoding="utf-8"))
            if d.get("status") != "accepted_development" or not d.get("retention_before"):
                continue
            for stage, before in d["retention_before"].items():
                after = d["retention_after"].get(stage, {})
                if after.get("loss", 0) > before.get("loss", 0) + 0.25:
                    retained = False
            break

        label, action = diagnose(seen, fresh, unseen, retained)
        records.append({
            "lesson_id": result.get("lesson_id", f"V2/Academy/{skill}"),
            "weights_sha256": state["weights_sha256"],
            "seen_train_accuracy": seen, "fresh_same_distribution_accuracy": fresh,
            "unseen_combination_accuracy": unseen, "retention_ok": retained,
            "diagnosis": label, "recommended_action": action,
        })

    report = {
        "schema": "mentra-learning-diagnosis-v1",
        "scope": "read-only; TRAIN diagnostics and declared development probes only; no sealed exam used for teaching",
        "sample_per_condition": SAMPLE, "lessons": records,
        "claim_boundary": "diagnostic indicators, not a mastery certificate; no automatic promotion",
    }
    (ROOT / "DIAGNOSIS.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = ["# Learning diagnosis (read-only)", "",
             "| Lesson | Seen-train | Fresh same-dist | Unseen combos | Diagnosis |",
             "|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['lesson_id']} | {r['seen_train_accuracy']:.0%} | "
                     f"{r['fresh_same_distribution_accuracy']:.0%} | "
                     f"{r['unseen_combination_accuracy']:.0%} | {r['diagnosis']} |")
    lines += ["", "Diagnostic indicators only; not mastery. No sealed exam item is used as training data."]
    (ROOT / "DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
