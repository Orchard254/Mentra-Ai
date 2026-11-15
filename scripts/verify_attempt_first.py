"""Windows-compatible, offline engineering verification; no learning qualification."""
from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    tests = [
        "tests/unit/test_student.py", "tests/unit/test_lesson_data.py",
        "tests/unit/test_coaching.py", "tests/unit/test_exercise_training.py",
        "tests/unit/test_memory.py", "tests/unit/test_progression.py",
        "tests/unit/test_orchestration.py", "tests/integration/test_attempt_first.py",
        "tests/unit/test_exercise_safety.py",
        "tests/architecture/test_module_contracts.py"]
    check = subprocess.run([sys.executable, "-m", "pytest", "-q", "--disable-warnings", *tests], cwd=root)
    if check.returncode:
        print("FAIL: essential engineering tests", flush=True)
        return check.returncode
    out = root / "runs" / ("attempt-first-verification-" + uuid.uuid4().hex[:12])
    out.parent.mkdir(parents=True, exist_ok=True)
    with (root / "runs").joinpath(out.name + ".log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "mentra", "v2", "academy", "demo",
                                 "--device", "cpu", "--out", str(out)], cwd=root, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print(f"FAIL: CPU demonstration; see {out}.log")
        return result.returncode
    validation = subprocess.run([sys.executable, "-m", "mentra", "v2", "academy", "validate",
                                "--manifest", str(root / "data/curricula/engineering_example/manifest.json"),
                                "--manifest", str(out / "fixtures/copy/manifest.json"),
                                "--manifest", str(out / "fixtures/join/manifest.json")], cwd=root,
                                capture_output=True, text=True)
    if validation.returncode:
        print("FAIL: example data validation\n" + validation.stderr)
        return validation.returncode
    report = json.loads((out / "demo.json").read_text(encoding="utf-8"))
    if report["engineering_status"] != "passed" or not report["rollback_verified"] or report["official_graduations"]:
        print("FAIL: demonstration invariant")
        return 1
    print(f"PASS: CPU tests, external fixture validation, two-lesson learning, replay and rollback.\nReports: {out}")
    print("No official graduation, mastery or GPU execution is claimed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
