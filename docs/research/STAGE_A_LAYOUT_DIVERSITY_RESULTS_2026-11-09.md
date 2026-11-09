# Mentra Stage A-L: layout-diversity adjudication — 2026-11-09

**Outcome: NO-GO for the preregistered layout-diversity improvement hypothesis.**

This is an exploratory **Stage A** neural learning result, not a sealed confirmation, Foundation V1 result, language-reasoning demonstration, or proof of replay-free continual learning. The protocol and byte-verified runner/tests were committed BEFORE running any Stage A-L optimizer step:
`docs/research/STAGE_A_LAYOUT_DIVERSITY_PREREG_2026-11-09.md`,
`mentra/stage_a_layout_diversity.py`,
`tests/test_stage_a_layout_diversity.py`.

## Execution and integrity
- Runtime: Python 3.13.5, PyTorch 2.10.0+cpu, 2 CPU threads; deterministic algorithms.
- Model unchanged: SharedRelationalStudent, 16,588 parameters, initialized identically for both paired arms for each seed.
- Seeds: 5301, 5302, 5303 (fresh relative to previous Stage A results).
- Arms: `fixed4` (source laws, g0..g3 throughout) vs `rotating16` (the same training laws, seeds, law order, batch count, optimizer and total examples; all g0..g15 layouts twice per demo-count over 8 epochs). All 16 rotating layouts shared by ALL rules within an epoch, avoiding law-ID input-position leakage.
- Both arms: AdamW lr=0.001, weight decay 0, 8 epochs, 1,296 steps and 82,944 example presentations per seed; 64-case homogeneous batches.
- Overall: **6/6 runs completed**, **7,776 actual optimizer steps**, **497,664 actual training presentations**, **36,864 development predictions**, **42.194 s wall time**.
- Public held-out-selection *rule pairs* used **only for evaluation**, 1,536 prediction rows at each of epochs 0, 2, 4, 8. The 20 publicly reserved coefficient pairs were **not scored**. There is no genuinely sealed terminal.
- Complete raw run JSON SHA-256: `e54dd4d491b61047305137c44d1dcb42c05fb980d26853cfa5c21159ecb64a3e`. The raw run artifact and training log were preserved in this conversation as downloadable files. The research source Git blob SHA-1 `43258c3972a16047d300a893590e837915fa17f9`, and test SHA-1 `1b8f2314bd46b06a3bca8c3d50b69e9dafb9aeb2`; both exactly matched local tested bytes.
- Postrun local mounted-research suite: **65/65 tests PASS**, not the entire Foundation repository suite. GitHub Actions remained manual dispatch only (out of account credits), no workflow execution requested.

## Primary end-point, epoch 8 (768 development examples per layout stratum per seed)

| Seed | Fixed4 unseen layouts | Rotating16 unseen layouts | Absolute difference | Fixed4 familiar layouts | Rotating16 familiar layouts |
|---|---:|---:|---:|---:|---:|
| 5301 | 97/768 = 12.63% | 86/768 = 11.20% | -1.43 pp | 237/768 = 30.86% | 142/768 = 18.49% |
| 5302 | 114/768 = 14.84% | 118/768 = 15.36% | +0.52 pp | 220/768 = 28.65% | 179/768 = 23.31% |
| 5303 | 89/768 = 11.59% | 98/768 = 12.76% | +1.17 pp | 248/768 = 32.29% | 159/768 = 20.70% |
| **Mean** | **13.02%** | **13.11%** | **+0.087 pp** | **30.60%** | **20.83%** |

Registered primary improvement signal: **ALL THREE** paired seed differences positive and mean unseen-layout gain >= **5.00 percentage points**. Both failed (2/3 seeds positive, mean gain only +0.087 pp). Secondary non-harm condition: rotating16 must not reduce familiar-layout accuracy by >5 pp on average; **failed** (mean drop **9.77 pp**). **Verdict: NO-GO** for this diversity schedule. No claims of statistically robust improvement with n=3.

## Predeclared checkpoints (three-seed averages; percent top-1)

| Epoch | Fixed4 unfamiliar | Rotating16 unfamiliar | Fixed4 familiar | Rotating16 familiar |
|---|---:|---:|---:|---:|
| 0 | 8.07% | 8.07% | 7.94% | 7.94% |
| 2 | 12.37% | 11.37% | 27.78% | 24.91% |
| 4 | 13.89% | 14.97% | 30.47% | 16.84% |
| 8 | 13.02% | 13.11% | 30.60% | 20.83% |

The rotating arm's epoch-to-epoch training accuracy and losses fluctuate more than fixed4's; this is a **possible nonstationarity mechanism**, not a demonstrated explanation. The experiment trains on four layouts per epoch and rotates those four between epochs, rather than interleaving all sixteen inside each epoch. Therefore the negative result refutes this *particular rotation schedule*, not every form of diversity.

## Next scientific decision

**Do not promote the shared student or merge experimental claims into Foundation V1.** Do not retune model learning rate or pick checkpoint epoch 4 post hoc to claim success. Before another optimizer run, preregister a distinct hypothesis contrasting *interleaved, stationary* geometry diversity versus four fixed layouts, with equal source case counts and fresh seeds and a truly private terminal set for confirmation. A separate meaningful **unrelated-source pretrained representation** comparator is still missing, and a five-skill zero-rehearsal retention experiment (Stage B) is still unperformed. Neither historical Foundation V1 gates nor owner-approved old verdicts changed.
