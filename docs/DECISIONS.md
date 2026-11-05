# Mentra AI — Versioned Decision Ledger

Each line records a locked or explicitly deferred rule, not a post-result reinterpretation. Historical protocols remain immutable.

- **V0.3** — Official model: 254,592 parameters; 2-layer, 4-head causal Transformer, 96 hidden units, 64-byte context, UTF-8 byte tokenizer, 256-token output vocabulary.
- **V0.3** — Local teacher selects lessons, trains student weights and checks narrow retention; official release promotion remains separate from research checkpoints.
- **V0.36** — Qualified research-only P00 delimiter copying is limited to four-character words from `abcdefghi`; two checkpoints share a V0.5 ancestor and are **not independent** lineages.
- **V0.37** — Marked-span task passed in one lineage but failed the preregistered joint lineage gate; do not promote weights or call it semantic agency.
- **V0.39** — Original five-symbol preflight alphabet `abcde`; successor ring `badce`; original candidate rules: constant, repeat2, cycle3, successor, C1 interleave-successor-constant, C2 shifted-cycle3.
- **V0.39** — Rule periods are respectively 1, 2, 3, 5, 10 and 15; each evaluated prefix must contain at least **two complete periods** and fit the 64-token context including its next-token answer.
- **V0.39** — Reject ambiguous cases where compatible candidate rules predict distinct next bytes; enforce split integrity and no future-answer leakage.
- **V0.39** — T1 = held-out symbol combinations at tested shorter lengths, with no reverse/rotation combination leakage; frozen checkpoint probing closed after repeat2 and cycle3.
- **V0.39** — T2 = length generalization to total sequence lengths 48–64, with the answer included; the original pilot was constant-only.
- **V0.39** — T3 = **deferred and not operationally defined or authorized**; no results or pass criterion may be invented under that label.
- **V0.40** — Repeat2 and cycle3 use the 12 single-byte symbols `abcdefghijkl`; split freezes 17/66 held-out unordered pairs and 55/220 held-out unordered triples with every ordering held out.
- **V0.40** — Repeat-only T1: 34 held-out ordered pairs at total lengths 5–24; T2: 24 seen ordered pairs at lengths 48–64; repeat training total lengths 4–24.
- **V0.40** — Cycle3 split declared but training deferred until V0.41; original V0.40 repeat evaluation grid was **500 examples** (retain this historical distinction).
- **V0.40** — Repeat examples-to-threshold = first checkpoint where unrestricted (256-way) T1 **and** T2 each reach 95% together; count all batch examples, not optimizer steps; mark nonattainment as right-censored.
- **V0.40** — Exact-set memorizer fallback uses only training-target frequencies; pooled success gate = restricted chance `p=1/12` plus `2*sqrt(p*(1-p)/N)`; it cannot exclude generic n-gram/copy rules.
- **V0.41** — All new runs evaluate every **250 training examples**, batch size 25, cap 20,000 per phase, AdamW at fixed LR 0.0005; no alternative grid selected after observing scores.
- **V0.41** — Cycle3 T1: 330 held-out ordered triples at total lengths 7–24; T2: 24 seen triples at 48–64; cycle3 training lengths 6–24.
- **V0.41** — Repeat long held-out-pair T1×T2 is diagnostic only; unrestricted 95% T1+T2 at the **same** 250-grid checkpoint controls stopping.
- **V0.41** — Formal transfer requires repeat→cycle3 to beat scratch by more than the larger population SD and to be faster in at least 4/5 paired seeds; censored thresholds are not imputed.
- **V0.41** — Owner final adjudication: **TRANSFER CRITERION NOT MET**. Do not edit/rerun V0.41 or reinterpret it as verified positive forward transfer.
- **V0.42 (preregistered, not run)** — Scratch cycle3 only; seeds 4201–4210, cap 200,000, 250-example grid, identical architecture/optimizer; T2b is seen triples at total lengths 25–47 and is diagnostic only.
- **V0.42 (preregistered, not run)** — 95% joint T1/T2 threshold and existing exact-lookup memorizer gate retained; no arms B/C, replay, successor, T3 or composite training authorized.

## 2026-11-05 — Owner adjudication: V0.42 a4 quarantine and recovery (locked)

- **KNOWN_TRUNCATED / QUARANTINED, do not edit or repair**: `benchmarks/v0.37_results.json` (25,281 bytes), `benchmarks/v0.39_frozen_T1.json` (25,678 bytes), `benchmarks/v0.40_heldout_symbol_sets.json` (10,874 bytes). All stop at line 1000 and are invalid JSON. Matching Git blob SHA is **not** proof of content completeness.
- **Historical headline numbers surviving outside corrupt raw JSON:** V0.37 final seed3601 **144/144**, seed3602 **127/144** (3/6 cells below 22/24) survive in `logs/EXPERIMENT_LOG.md` and `MENTRA_WORKSTATE.json`; V0.39 frozen checkpoint probes did not meet the 95% gate in `logs/EXPERIMENT_LOG.md`, while the separate, valid constant-offset pilot reports **425/425** across five seeds; V0.40 split counts **17/55 unordered**, **34/330 held-out ordered**, repeat mean threshold **1100±200** and constant **425/425** survive `logs/EXPERIMENT_LOG.md`, `docs/DECISIONS.md` and `benchmarks/v0.40_summary.json`. The V0.37 and V0.39 corrupted full raw metrics **cannot** be independently reconstructed from their Git JSON.
- **Owner-authorized quarantine exception:** the three filenames above are excluded from the blocking parse requirement **only** as known historical quarantined inputs; every *new* JSON must parse, have a complete structure, and survive remote post-commit readback with exact SHA-256 equality.
- **Split recovery:** `benchmarks/v0.40_heldout_symbol_sets_repaired.json` is a *new* complete recovery from the 17,348-byte historical Library copy; the original frozen path remains unchanged. Its six arrays reproduce the original seeds 4110/4111, and the unordered heldouts also exactly match the **independently recorded V0.40 report text** (17 pairs and 55 triples). See amendment a4 for SHA-256 and precise frozen lists.
- **a3 sealed T2 remains locked:** re-derivation with Python `random.Random(4299)` from repaired `train_cycle3` excluding original T2 yields the same 24 ordered triples in the same order as a3; all eligibility, split exclusion and symbol-coverage checks pass. The a2 superseded sealed list remains forbidden.
- **Commit-path integrity probe:** a throwaway JSON containing exactly **2,000 lines / 1,998 integers** was committed as `tests/fixtures/v042_a4_2000_line_commit_probe.json` at commit `fe89a82d0d1e8c6e3e09097f3f2090d1a3f50303`; fetched contents matched exactly, all 2,000 lines returned, JSON parsed, so no general 1,000-line commit limit was observed. V0.42 result writes nevertheless use **minified one-line JSON** and mandatory GitHub API readback + SHA-256 verification, with per-arm Actions artifacts.
- **V0.42 scope:** owner authorizes only scratch cycle3 arms A_offset and D_no_offset, 10 paired seeds, original a1–a3 optimizer/model/data/gates unchanged, NO weights, NO transfer/replay/successor/T3. Run pre-optimizer checks with the *repaired* frozen split in the actual runner. Abort on failure; if a seed job fails, rerun only that seed from fresh scratch. No mid-run scientific protocol changes.
