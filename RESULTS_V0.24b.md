# Mentra V0.24b — Prefix-symbol diversity under paired CPU budgets

**Status:** Completed exploratory matched-update study on 4 November 2026. **No model promotion or saved weights.** The official release remains V0.3.

## Rationale and experimental custody

V0.23 reproduced exactly from the saved archive in an independent rerun (both seeds, all evaluated scores and small old-skill sentinels). Because V0.23 varied prefix *length* using only spaces, V0.24b asked whether exposing an additional, semantically irrelevant prefix *symbol* would improve behavior when leading tokens were varied but their length and underlying actor/action roles stayed constant.

A V0.24 initial protocol and code were committed before the run. The first attempt to execute **stopped before any training or evaluation** because the implementation used direct Python equality to compare an in-memory tuple-bearing protocol to its JSON-list round-trip representation. The code was repaired, versioned **V0.24b**, and a new frozen protocol was committed **before** any model run. The original V0.24 artifacts remain in Git history; no earlier results were claimed.

- Precommitted repaired executable: [`mentra/prefix_surface_v024.py`](mentra/prefix_surface_v024.py), code SHA-256 `21a42180ad6159ad2775c682973e51bf70df447ab3729121d4f0dd3c60b88be6`.
- Frozen repaired protocol: [`BENCHMARK_V0.24b_PREFIX_SURFACE_PROTOCOL.json`](BENCHMARK_V0.24b_PREFIX_SURFACE_PROTOCOL.json), internal canonical JSON self-hash `8efd6f1d53616a01d701c934892a032a649164a426cf0a9d1dcafac2a5cc8c4e`.
- Archived original source checkpoint: V0.10 seed1012 contrastive, SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`. This source is not the official release.
- Raw result: [`benchmarks/v0.24b_prefix_surface.json`](benchmarks/v0.24b_prefix_surface.json), SHA-256 `b26a2e82dc15b424e4c14dfef26d288a79eb53a512c8cd87e0889c255c198e53`.
- Targeted guardrails: [`tests/test_prefix_surface_v024.py`](tests/test_prefix_surface_v024.py), **4/4 passed**.
- CPU PyTorch 2.10.0+cpu, 2 threads. Measured main run **13.907 seconds**; independent recomputation **13.676 seconds**. All machine-reported fields except the intentionally variable elapsed time matched exactly.

## Matched experiment

Three optimizer seeds (2401, 2402, 2403), two teaching policies, each **80 AdamW steps** at learning rate `1e-4`, minibatch size 16, gradient norm clipped to 1.0. Every arm used the identical source weights, semantic examples, four question roles, sampled prefix lengths 0–3, sequence length budget and older-task replay batches for a given seed. The only training distinction was the prefix *symbol* on new examples: always a space (`space_only`) versus independently sampled spaces or underscores (`space_underscore`). Because the model uses fixed training windows, the matched arms also have identical tensor shapes per update, not just equal optimizer step counts. The prefix symbol and no other part of the actor/action task changed.

At the single predetermined endpoint (step 80), models were scored using greedy four-answer exact correctness, with **four oriented sentences per family per optimizer seed**. The probe includes the known base format; unseen 4/5-symbol shifts using spaces or underscores; a 4-tilde shift never taught by either arm; and two never-trained complete combinations of known five-letter words at 4-space and 4-underscore shifts. Some underlying component words and base punctuation have already been exposed in earlier experiments. This is explicitly **exploratory**, not fresh independent general-language evidence.

## Results — all four roles correct in each sentence

| Probe | Spaces only /12 | Spaces + underscores /12 |
|---|---:|---:|
| Original, zero-prefix format | **12** | 10 |
| Seen semantic pairs, +4 spaces | 3 | **4** |
| Seen semantic pairs, +5 spaces | 2 | **7** |
| Seen semantic pairs, +4 underscores | 0 | **2** |
| Seen semantic pairs, +5 underscores | 0 | **1** |
| Seen semantic pairs, +4 tildes (untrained symbol) | 0 | **2** |
| New combinations of known words, +4 spaces | 3 | **4** |
| New combinations of known words, +4 underscores | 0 | 0 |

**Per-seed variability matters:** on +5 spaces the mixed arm scored **2/4, 1/4 and 4/4** across seeds. Its 2/12 +4-underscore successes and 2/12 +4-tilde successes both came from the same **single seed 2402** (the other two seeds got 0/4). Therefore, there is no credible claim yet that this method robustly learns arbitrary prefix-symbol invariance.

At +4 spaces, the mixed arm's pooled per-role counts were first actor **11/12**, last actor **12/12**, first action **7/12**, and last action **6/12**, versus **12/12**, **12/12**, **3/12**, **11/12** for the space-only arm. This is a role-specific tradeoff, not universal improvement. The unmixed arm retained perfect base accuracy 12/12; the mixed arm fell to 10/12. The unchanged source model answered **0/4 complete sentences** in every named family at step 0.

All arms preserved **12/12 copying** on the small V0.23 legacy sentinel. However, baseline earlier skills were already weak: prior-order `last_who` **0/8** and original QA `action` **0/8** before training. Other old-role sentinel scores changed across trained arms. These short sentinel slices cannot establish the strict historical per-skill retention requirement.

## Scientific interpretation

**Narrow positive signal:** Adding a second training prefix symbol improved accuracy in several specific formats at identical update budgets, particularly the five-space shift (7/12 versus 2/12). A model trained only with spaces never completed any full underscore-prefix or tilde-prefix sentences. This supports further study of surface sensitivity, but not a claim of transferable syntax understanding.

**Important negatives:** The mixed arm is worse on the original format, only one seed solves any complete unseen-symbol cases, and its accuracy remains near zero on several semantic recombinations. All seeds share **one pre-existing research source checkpoint** and the training corpus has only two word-pair quadruples, both orientations. The 12 scored sentences per method are **not 12 statistically independent training trials**. No generalization significance claim is justified.

**Decision:** Stop repeated prefix-character augmentation as the primary development strategy. The next research gate should examine whether the **absolute positional embeddings and training objective** encourage brittle token-location shortcuts. Before changing architecture, define a matched-parameter and matched-compute comparison against the existing 254,592-parameter Transformer using genuinely new lexical/task families and full per-role historical retention. Favor CPU-only diagnostics; do not scale size, add services, promote V0.3, or tune against these now-exposed evaluation strings.

No final benchmark was opened, no checkpoint binary persisted, and no official weights were replaced.
