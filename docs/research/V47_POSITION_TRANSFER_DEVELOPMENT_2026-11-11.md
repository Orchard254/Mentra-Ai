# Mentra V47 — position-transfer stress test and action-localization ambiguity

**Status:** DEVELOPMENT-ONLY NEGATIVE GENERALIZATION FINDING. **Date:** 2026-11-11. **Research PR:** [Orchard254/Mentra-Ai #26](https://github.com/Orchard254/Mentra-Ai/pull/26). **Original scientific breakthrough: NOT MET.** Do not merge or touch protected seeds. No native V46 historical runtime certification is claimed.

## Question and locked test conditions

Does V47's repaired, normalized action-localized native factor reader survive a change of sentence layout, and does a training-only correction to an action-location tie improve it without access to hidden factor bits?

The exact Git-blob-verified V46/V47 modules were used with PyTorch **2.10.0+cpu**, Python **3.13.5**, two CPU threads. The original historical report used Python 3.12.14/PyTorch 2.15.0+cpu; the difference in historical V46 coverage on development seed 64703 is **still unresolved**. The sealed V46 cohort 64801–64805 was not opened.

Existing, repeatedly used development seeds: **64701–64703**. For each, the original 200-step AGENT source pretraining uses the unchanged original eight-token order. The same unchanged V46 512 action-ID triplets and 512 same/different verifier bits are transported by a fixed, content-preserving input permutation; no new examples or factor-state labels are requested. V47 factor readout updates: **50 AdamW steps per arm**, each using its 4×64 graph pseudo-target presentation pattern. The target solver is the **same engineered affine GF(2) learner** trained from the original **eight teacher task labels per task**. No source model weights change during factor adaptation.

We pre-specified three development-only input variants in code: `original` (tokens unchanged), `reversed` (interior token positions 1..6 reversed), and `alternating` (deterministically original or reversed based on observed agent-token parity, invariant under the four labeled actions). Prefix and suffix tokens, task labels, actor/patient identities and all Boolean truths remain identical. The experimental layout source code is `scripts/benchmark_v47_position_transfer_dev.py`; raw records are in `V47_POSITION_TRANSFER_DEV_RESULTS_2026-11-11.json`.

**Important post-hoc boundary:** after seeing seed 64701's reversed-layout failure, we devised a *development-only* alternate position finder. The legacy finder chooses the first maximal action-specific-change position. A voice toggle also swaps the two noun slots. Once positions are reversed, the first high-contrast slot is a **noun position**, not the two-valued voice marker. The alternative requires a position to change for every target-action example and none for other actions, then chooses the **unique candidate with fewest observed token values**; ambiguous ties or missing single positions are refused. It charges an extra unlabeled calibration pass because the legacy reader initially calibrates at its mistaken position. This is an informed diagnostic repair, **not preregistered or independently confirmed**.

## Direct results: all three existing development seeds

Each row totals **1,920 possible new-task answers** across three seeds (640 per seed; five new skills after source), and each complete chain requires all six task laws mastered. `0 / 0` means the downstream rule learner **abstained**, not that 1,920 attempted predictions were wrong.

| Input layout, reader | Correct / answered / possible | Complete chains | Pertinent factor results |
|---|---:|---:|---|
| Original layout; V47 pretrained repaired | **1,920 / 1,920 / 1,920** | **3/3** | All four factors **128/128** each per seed, up to sign |
| Reversed layout; unchanged V47 pretrained | **0 / 0 / 1,920** | **0/3** | Voice **70,65,70 /128**; verb **128,105,67** |
| Reversed layout; unchanged V47 scratch | **0 / 0 / 1,920** | **0/3** | Voice **66,69,68 /128** |
| Reversed; cardinality location + pretrained | **1,732 / 1,920 / 1,920** | **1/3** | Voice fixed **128/128**; verb **128,105,67 /128** |
| Reversed; cardinality location + scratch | **1,920 / 1,920 / 1,920** | **3/3** | All four **128/128** each seed, up to sign |
| Alternating layouts; original pretrained finder | **499 / 768 / 1,920** | **0/3** | All four factors unstable |
| Alternating layouts; original scratch finder | **119 / 256 / 1,920** | **0/3** | All four factors unstable |
| Alternating layouts; strict cardinality location | **No location assigned** | **0/3** | Refused all 3 seeds: no exclusive single position |

Additional negative control: the **original pretrained reader**, transferred to the reversed test inputs **without factor-encoder updates**, answers **0/1,920**. In the alternating condition this frozen factor reader can still generate some confident but wrong downstream answers (1,076 correct of 1,408 answered), so unrestricted adaptation to unseen layouts is unsafe. **The downstream solver is still fitted using existing current-task labels**; “no factor updates” does not mean zero new task labels.

The results show two separate bottlenecks: (1) the legacy location finder confuses a correlated noun swap with the voice marker; (2) even after correcting the voice location, the pretrained model's verb parity is not reliably acquired in two seeds under the same 50 updates. A scratch model with exactly the same corrected reader and feedback fully recovers the reversed layout, so these runs give **no pretrained transfer advantage**.

## Read-only feature-accessibility probe (diagnostic, not operational)

We tested whether the pretrained reversed-position factor information had been erased from its native representation. The separate **supervised ridge diagnostic** fits from **256 TRAIN rows × four true factor bits = 1,024 privileged labels per seed**, then audits 128 heldout rows. These labels are used **only inside the read-only probe**, never in V47 reader training, verifier graph, cardinality selection or source-model gradients. No model weights change during diagnostic inference. This is an upper-bound measurement, not an extra available label budget or a deployed factor readout.

| Development seed | Scratch diagnostic: voice, verb, negation, tense | Pretrained diagnostic: voice, verb, negation, tense |
|---|---|---|
| 64701 | [128,128,128,128] | [128,128,128,128] |
| 64702 | [128,128,128,128] | [128,128,128,128] |
| 64703 | [128,128,128,128] | **[128,125,128,128]** |

The pretrained representation is **mostly linearly readable even at the reversed verb position**, but the graph-trained classifier reaches just **67/128** on that channel in seed 64703. That points to a representation-access, optimization or supervision-conditioning issue, not complete information destruction. It does not isolate which of those mechanisms caused the remaining deficit.

## Why this does not demonstrate broader intelligence

- **Not historical certification:** V46 archived zero-coverage pretrained result remains different from the current exact-source current-runtime seed64703 (264/384 answered). Pinned historical Python/PyTorch is unavailable here and the historical mismatch gate stays failed.
- **No fresh-seed confirmation:** all three development seeds had been used repeatedly. The new cardinality policy was derived after observing seed64701 and cannot be claimed independent on 64702/64703.
- **Not general content understanding:** all rows retain the identical synthetic 8-token multiset; permutations are engineered, four stable action identities are supplied, and the strict fixer needs an action-exclusive *single position*. It **fails closed** on mixtures of layouts, instead of adapting.
- **No zero-shot reuse or efficiency proof:** the cardinality repair requires all 512 supervised actions and 512 verifier bits, 50 new optimizer steps and extra unlabeled calibration, plus 200 historical source steps for pretrained. The scratch control reaches the same or better results with **50** adaptation updates and no source-pretraining cost.
- **No shared-plasticity retention:** the old source model is deliberately frozen while the factor head and separate rule hypotheses are trained. The GF(2) rule family and train labels are teacher-supplied.
- **Up-to-sign diagnostic:** factor scoring takes the better of two signs **posthoc**. The system cannot choose the sign using heldout answers. Operational downstream signs must be calibrated with current-task supervision, which is charged.
- **Verifier graph risk remains:** false bridge-edge feedback may flip a component undetectably; disconnected components remain unidentifiable.

## Gate and next decision

The combined local V46/V47 research suite (including the 9 authentic integration tests) passes **89/89** with zero skips on the current Python 3.13.5/PyTorch 2.10.0 CPU dependency subset. The new position tests inject missing action classes, broken double toggles, equal-cardinality ties and protected seeds; all are rejected. Any future claims require exact GitHub readback and reproduced raw outputs. The earlier historical V46 gate **is not green**.

**Recommended next experiment:** a context/content-based reader that can track multiple candidate positions within a *single sample*, with negative controls against fixed layouts and semantic drift. But the high-priority cross-runtime V46 historical mismatch still needs the original pinned environment and checksum/activation comparison. Do not open any sealed seeds until the protocol is locked and source reproduction reconciled.
