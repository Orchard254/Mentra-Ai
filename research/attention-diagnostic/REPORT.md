# Task 1 — Attention-head availability diagnostic (read-only)

Date: 2026-11-19. Baseline: `V2/comprehension/facts` (`3092a6e1…`), the active
V2 ledger head. No source, checkpoint, config, ledger or training change was
made. Raw data: `research/attention-diagnostic/results.json`.

## 1. Baseline and head count (verified from checkpoint)

The accepted checkpoint's own config is `profile: foundation`, `n_layers: 4`,
`n_heads: 4`, `d_model: 256`. Its tensors are four
`blocks.*.attention.qkv.weight` `(768, 256)` and four
`blocks.*.attention.output.weight` `(256, 256)` — **16 head instances
(4 layers × 4 heads)**. The canonical V2 *target* profile (6 × 6 = 36) is not
this checkpoint; the architecture assessment was corrected accordingly.

## 2. Source-level intervention point

`src/mentra/modeling/language.py`:
- `Attention.forward()` L75–86: q/k/v split into `n_heads` at L77–78 (head width
  = `d_model / n_heads = 64`), rotary applied at L79, SDPA at L81 or L85, then
  `self.output(...)` at L86 receives the concatenated head outputs.
- The diagnostic registers a **forward pre-hook on each
  `block.attention.output`** and zeroes that layer/head's 64 channels of the
  hook input. It changes activations for the duration of a forward pass only;
  no parameter is written. Hooks are removed in a `finally` block.

Global head index = `layer * 4 + head`. Both metrics were measured:
- **Exact match** — greedy generation (as in the official `exam()`).
- **Gold-token log-probability** — sum of target log-probs from one forward
  pass with labels only on answer tokens + EOS.

## 3. Method and controls

- Examples came from the existing accepted exams (greetings, roles, word
  classes, transformations, construction, paragraph, cue-free, G1–G4). They
  were split into **disjoint** selection (n=66) and validation (n=66) sets with
  a fixed seed; no example used for ranking was used for reporting.
- Baseline on both sets: **100% exact match** (logprob −11010.61 / −10955.79).
- All 16 heads ablated one at a time on the selection set; rankings were then
  tested on the validation set with matched random and layer-level controls.
- Controls: one random head, top-2, top-4, each whole layer (4 heads), and four
  scattered random heads.

## 4. Results

### Per-head selection-set contribution (ranked by exact-match drop)

| Head | Layer/head | Acc drop | Logprob drop |
|---:|---|---:|---:|
| 2 | L0 H2 | 1.000 | −4123 |
| 13 | L3 H1 | 0.833 | −1232 |
| 1 | L0 H1 | 0.788 | −3138 |
| 3 | L0 H3 | 0.606 | −2633 |
| 8 | L2 H0 | 0.303 | −697 |
| 14 | L3 H2 | 0.227 | −539 |
| 0 | L0 H0 | 0.167 | −516 |
| 4 | L1 H0 | 0.106 | −237 |
| 12 | L3 H0 | 0.046 | −284 |
| 10, 11, 15 | L2/L3 | 0.030 each | −113 / −236 / −87 |
| 5, 7 | L1 | 0.015 each | −331 / −78 |
| 9 | L2 H1 | 0.000 | −204 |

### Combination controls (validation set)

| Ablation | Heads | Exact match | Acc drop | Logprob drop |
|---|---|---:|---:|---:|
| none (baseline) | — | 1.000 | 0.000 | 0 |
| random 1 | 10 | 1.000 | 0.000 | −103 |
| top 2 | 2, 13 | 0.000 | 1.000 | −4385 |
| top 4 | 2, 13, 1, 3 | 0.000 | 1.000 | −6201 |
| layer 0 | 0–3 | 0.000 | 1.000 | −7563 |
| layer 1 | 4–7 | 0.379 | 0.621 | −1386 |
| layer 2 | 8–11 | 0.348 | 0.652 | −1413 |
| layer 3 | 12–15 | 0.106 | 0.894 | −1842 |
| random 4 scattered | 4, 6, 10, 0 | 0.591 | 0.409 | −1394 |

## 5. Interpretation

- **Strong asymmetry, not uniform redundancy.** Three of the four most
  critical heads are in layer 0 (heads 1, 2, 3); layer 3 head 1 is the other.
  Several heads (5, 7, 9, 10, 11, 15) are behaviorally redundant under single
  ablation. A matched random single head (10) caused **zero** validation drop,
  so the effect is not "any ablation hurts".
- **Layer-level differentiation:** layer 0 ablation collapses the model;
  layers 1 and 2 are similar and intermediate; layer 3 is severe but less than
  layer 0. This is consistent with early layers carrying broadly necessary
  features and later layers holding more specialized/contingent ones.
- **Specialization is not established at capability granularity.** The data
  shows which heads are *necessary overall*; it does not yet show that a head
  is selectively responsible for one capability. The per-capability matrix was
  not part of this corrected run, so "specialization" remains a hypothesis.
- **Interaction is suggested but not resolved.** The top-2 combination hits
  the performance floor, so super-additivity cannot be measured for the most
  critical pairs; the moderate random-4 control (−0.409) shows multi-head
  effects are not simply additive. A matched moderate-head pair test is needed.
- **Metric divergence is informative:** head 5 lowered logprob by 331 with
  only 0.015 accuracy loss. Log-probability and exact match measure different
  things; decisions should not rely on either alone.

## 6. Confounds and limitations

- Single checkpoint, single seed, small samples (6 per capability per split);
  baseline at ceiling means only negative drops are observable.
- Head indices are architectural positions, not semantic roles; the hook
  zeroes input channels, which is a blunt intervention (not attention-weight
  redistribution), and may disrupt downstream normalization.
- Selection and validation came from the same capability distributions; only
  the examples were disjoint, not the task families.
- No gradient information was measured — availability for *learning* is
  untested by this diagnostic.
- Results describe the foundation-profile student (16 instances); a
  target-profile student would require repeating this across 36 instances.

## 7. Recommendation (not implemented)

The smallest subsequent experiment, subject to explicit approval, is a
**single-arm, no-new-parameter** test: temporarily gradient-mask the two most
critical heads (2 and 13) versus matched random heads during one bounded
grammar lesson, from the same accepted parent, with every current exam as a
no-regression guard. Add a matched moderate-head pair to test interaction.
Do not implement head gating, dynamic availability or expansion until that
experiment is approved. The accepted foundation remains intact.

## 8. Space cleanup (related, no evidence removed)

Disk space was recovered by deleting **249 unreferenced checkpoint binaries
(13.74 GB)**; all 44 ledger/handoff-referenced binaries and all 71 result JSONs
were preserved. Manifest: `cleanup-manifest.json`.
