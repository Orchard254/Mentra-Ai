"""Bounded two-lesson demonstration and matched multi-seed method comparisons."""
from __future__ import annotations

from pathlib import Path

from ..artifacts.language import atomic_json
from ..artifacts.runs import atomic_text
from ..curriculum.progression import read_ledger
from ..data.exercise_fixtures import write_fixtures
from .runner import run_lesson


def demo(out: str | Path, *, device: str = "cpu", seed: int = 42) -> dict:
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    a, b, failure = write_fixtures(out / "fixtures")
    ledger = out / "lineage" / "ledger.json"
    first = run_lesson(a, out / "copy", ledger, experiment=True, device=device, seed=seed)
    second = run_lesson(b, out / "join", ledger, experiment=True, device=device, seed=seed)
    safe_before = read_ledger(ledger)["safe_checkpoint"]
    rejected = run_lesson(failure, out / "failure", ledger, experiment=True, device=device, seed=seed)
    safe_after = read_ledger(ledger)["safe_checkpoint"]
    if rejected["decision"]["status"] != "rejected" or safe_before != safe_after:
        raise RuntimeError("deliberate rejection did not preserve the safe parent")
    result = {"schema": "mentra-attempt-first-demo-v1", "engineering_status": "passed",
              "official_graduations": 0, "lesson_results": [
                  {"lesson": r["lesson"]["id"], "decision": r["decision"]["status"],
                   "transfer": r["assessments"]["transfer"]["accuracy"],
                   "exam": r["assessments"]["examination"]["accuracy"],
                   "costs": r["training"]["costs"], "candidate": r["candidate"]}
                  for r in (first, second, rejected)], "rollback_verified": safe_before == safe_after,
              "learning_claim": "None. Zero-threshold engineering transitions are not mastery.",
              "reports": [str(out / name / "report.json") for name in ("copy", "join", "failure")]}
    atomic_json(result, out / "demo.json")
    atomic_text("# Attempt-first engineering demonstration\n\n"
                "Engineering: passed. Official graduations: 0.\n"
                "Copy and join use zero-threshold engineering gates to exercise continuation.\n"
                "The deliberate impossible-answer fixture is rejected; safe weights are preserved.\n"
                "See demo.json and each lesson summary.md for actual neural scores and costs.\n",
                out / "summary.md")
    return result


def compare(manifests: tuple[str | Path, ...], out: str | Path, *, seeds: tuple[int, ...],
            device: str = "cpu", checkpoint=None, checkpoint_sha256=None, experiment=False) -> dict:
    """Same weights/labels/updates per paired seed; exposure overhead is NOT concealed."""
    if not manifests or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("comparison requires lessons and unique seeds")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in seeds:
        for method in ("attempt-first", "teach-first"):
            ledger = out / str(seed) / method / "lineage" / "ledger.json"
            reports = []
            for index, manifest in enumerate(manifests):
                report = run_lesson(manifest, out / str(seed) / method / str(index), ledger,
                    checkpoint=checkpoint if index == 0 else None,
                    checkpoint_sha256=checkpoint_sha256 if index == 0 else None,
                    experiment=experiment, seed=seed, device=device, method=method)
                reports.append(report)
                if report["decision"]["status"] == "rejected":
                    break
            rows.append({"seed": seed, "method": method, "lessons": reports})
    paired = []
    for seed in seeds:
        arms = {r["method"]: r for r in rows if r["seed"] == seed}
        for index, (a, b) in enumerate(zip(arms["attempt-first"]["lessons"], arms["teach-first"]["lessons"])):
            if index == 0 and a["parent"]["weights_sha256"] != b["parent"]["weights_sha256"]:
                raise ValueError("paired comparison must start from identical native weights")
            ac, bc = a["training"]["costs"], b["training"]["costs"]
            if any(ac[k] != bc[k] for k in ("updates", "new_labels", "replay_labels")):
                raise ValueError("comparison training budgets are not matched")
            paired.append({"seed": seed, "lesson": a["lesson"]["id"], "matched_training_budgets": True,
                           "attempt_parent_weights_sha256": a["parent"]["weights_sha256"],
                           "teach_parent_weights_sha256": b["parent"]["weights_sha256"],
                           "later_lineage_divergence_permitted": index > 0})
    result = {"schema": "mentra-teaching-comparison-v1", "individual_results": rows, "paired_checks": paired,
              "conclusion": "No presumed winner. Inspect acquisition, transfer, retention and all-in costs separately.",
              "method_contract": "The same verified targets and schedule are used. Attempt-first assesses before "
                                 "guidance; teach-first presents worked guidance before initial practice. "
                                 "Supervised guided rows use the guidance actually required/shown in each arm; "
                                 "alternating independent rows remove assistance. Input/exposure costs may differ. "
                                 "No labels are selected using examination outcomes."}
    atomic_json(result, out / "comparison.json")
    atomic_text("# Teaching-method comparison\n\n" + result["conclusion"] +
                "\nIndividual seed responses, exposures, times and costs: comparison.json\n",
                out / "summary.md")
    return result
