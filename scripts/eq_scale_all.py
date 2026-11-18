"""Run the full eq_scale grid (3 sizes x 3 seeds) sequentially.

Writes each result to output/eq_scale/n<size>_s<seed>/result.json. Safe to resume:
existing run dirs are skipped.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

OUT = Path("output/eq_scale")
STEPS = {2500: 2500, 10000: 4000, 50000: 6000}

for size in (2500, 10000, 50000):
    for seed in (1, 2, 3):
        tag = f"n{size}_s{seed}"
        result = OUT / tag / "result.json"
        if result.exists():
            print(f"SKIP {tag} (exists)", flush=True)
            continue
        print(f"RUN  {tag} steps={STEPS[size]}", flush=True)
        rc = subprocess.call([sys.executable, "scripts/eq_scale_experiment.py",
                              "--size", str(size), "--seed", str(seed),
                              "--steps", str(STEPS[size])])
        print(f"DONE {tag} rc={rc}", flush=True)

# Summary of whatever finished; MISSING for anything not computed.
rows = []
for size in (2500, 10000, 50000):
    for seed in (1, 2, 3):
        tag = f"n{size}_s{seed}"
        p = OUT / tag / "result.json"
        if p.exists():
            r = json.loads(p.read_text())
            rows.append({"size": size, "seed": seed,
                         "balanced_accuracy": r["balanced_accuracy"],
                         "same_recall": r["same_recall"],
                         "different_recall": r["different_recall"],
                         "constant_baseline": r["constant_baseline"],
                         "passed": r["passed"],
                         "examples_seen_when_bar_first_reached": r["examples_seen_when_bar_first_reached"]})
        else:
            rows.append({"size": size, "seed": seed, "balanced_accuracy": "MISSING",
                         "same_recall": "MISSING", "different_recall": "MISSING",
                         "constant_baseline": "MISSING", "passed": "MISSING",
                         "examples_seen_when_bar_first_reached": "MISSING"})
(OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
print(json.dumps(rows, indent=2), flush=True)
