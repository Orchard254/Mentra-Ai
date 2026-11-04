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
