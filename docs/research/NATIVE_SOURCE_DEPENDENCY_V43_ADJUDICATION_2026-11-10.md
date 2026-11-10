# Mentra V43 — source qualification and native-path dependency

**2026-11-10. Final verdict: SOURCE_GATE_PASS; PRETRAINED_NATIVE_TRANSFER_NOT_DEMONSTRATED; FULL_END_TO_END_CERTIFICATION_FAIL.** Existing PR #26 remains draft/unmerged. All V42, earlier research, and frozen Foundation verdicts remain unchanged.

## Prospective integrity

The fixed code, tests, protocol, and original native Transformer were committed and fetched back from GitHub **before** any reserved V43 fresh scoring. Original code SHA-1s: `native_source_dependency.py` **366b1d6dc455fa17422383641e00c543554b5938**; focused tests **b967eb50b3b489366f78b9747086911a27bd22ad**; protocol **2a2527e7e6bfb512b1a078eac35ccf66cfee246d**; frozen original `mentra/model.py` **ccd3fa1e626a4438bfa4b4417a3b61a0608731ed**. All exact remote Git blobs matched locally tested bytes. **10/10 targeted CPU tests passed before and after fresh.** The complete original-repo CI was **not** executed.

Five preregistered seeds **62401–62405**, 25 policy-arm records, no substitutions or repeated fresh evaluations. Four distinct factor-training experiments per seed, because qualified gated/ungated policies share the same trained full-sidecar result. Independent read-only verification reproduced all counts and gate decisions. Complete raw fresh JSON: **90,596 bytes**, SHA-256 `572ed9717d49513262d7612151751ceffa7f830ec67bf17d08706eac1ed4ce7a`; stored in the user evidence archive, **not** claimed to be fully uploaded to GitHub.

## Results: five independent seeds

Six synthetic tasks, five newly learned after AGENT, yield **3,200 possible new-task answers** (5 seeds ×5 tasks ×128 test examples).

| Arm | Complete six-skill chains | Correct / answered / possible |
|---|---:|---:|
| **Gated pretrained full sidecar** | **4/5** | **2,560/2,560/3,200** |
| Ungated pretrained full sidecar | 5/5 | 3,200/3,200/3,200 |
| **Token-identity shortcut only, native path disabled** | **5/5** | **3,200/3,200/3,200** |
| Native representation path only, shortcut disabled | **0/5** | **648/896/3,200** |
| Source-free full scratch sidecar | **5/5** | **3,200/3,200/3,200** |

Native-only produced **28% coverage** and ~**72.3% conditional accuracy** where it answered; the remaining 2,304 predictions were withheld rather than scored wrong. Exact learned factor states were absent for some channels, preventing the affine task solver from identifying a unique law. Conversely, shortcut-only matched full pretrained on all tested six-skill chains while receiving no native Transformer information in its forward outputs. Thus the apparent V42/V43 success is attributable **to a newly trained independent token-identity pathway in this controlled setting**, not evidence of effective forward transfer from the old AGENT-trained Transformer.

## Gate behavior: seed 62405

The new **validation-only** gate requires >=92/96 source validation correct and a first two-consecutive >=95% validation mastery checkpoint. Fresh old-source validation results: **96,96,96,96,48**. Independent heldout scores (audit only) were **128,128,128,128,51**. Seed **62405** failed both validation checks; the gated policy refused it **without training a reusable child, requesting new task teacher labels, or producing future-task answers**. All four other sources passed, and their gated sidecars each answered 640/640 new heldout queries correctly. The separate ungated diagnostic still trained on 62405 and succeeded on new laws, but **did not repair or qualify the original source**.

The gate therefore **passed its actual fail-closed refusal test**, not merely a unit-test simulation. However **only 4/5 sources qualified**; this violates the prospectively fixed five-source qualification requirement. Gated new-skill coverage was **80%**, not 100%, despite perfect accuracy conditional on answering.

## Retention and costs

The original pretrained native and AGENT route remained bytewise frozen, preserving every originally correct old answer; this is **structural retention**, not a shared-neural-plasticity breakthrough. Each old source receives 200×32=6,400 supervised gradient presentations (256 distinct old train labels, 96 validation). Each factor arm trains 300×64=19,200 action-supervised presentations using 512 labelled intervention triples. The six laws each require at most eight teacher-labelled factor states (48 labels per completed chain), with symbolic, not neural, law fitting.

Across five fresh seeds the gated policy incurs **1,000 source optimizer steps plus 1,200 factor optimizer steps =108,800 supervised gradient presentations** and produces 2,560 new answers. Matched scratch incurs **1,500 factor steps=96,000 presentations** and produces 3,200. No cumulative training or annotation economy over scratch is demonstrated. Physically executing the diagnostic ungated and gated policies was **not double-counted as separate training** for qualified seeds.

## Prospective gate status

- **PASS:** source/test/prereg integrity, local post-test and independent verifier; actual validation-only refusal on 62405; bounded six-skill acquisition 4/5; zero old forgetting by freeze.
- **FAIL:** all-five source qualification (4/5), original native pathway contribution (native-only 0/5 versus shortcut-only 5/5), source-pretraining learning-efficiency advantage versus scratch, full preregistered end-to-end certification.

Stable externally named action IDs, binary-toggle transitions, supplied synthetic grammar, and a prelisted 32-hypothesis affine GF(2) rule class are still experimental scaffolding. This is not autonomous semantic learning or unknown-meaning-change safety. Five public seeds are not a sealed independent external benchmark.

## Next: V44 mechanism challenge

Retain the validated source qualification gate but **do not** assume the V42 sidecar has learned transferable native knowledge. Remove the token-ID bypass, vary observation encodings across environments, and test whether a **small trainable native low-rank residual** with old-skill consistency constraints can learn the factors *without* copying the Transformer or replaying prior labels. Compare full scratch and native-frozen references under matched optimizer/label/capacity budgets. Challenge with non-affine new task rules and unseen factor-state combinations; keep truthful new evidence required for semantic drift repair. All such follow-up training must use separately preregistered seeds, never V43's fresh seeds as an unmarked tuning set.

**The V43 scientific conclusion is a negative native-transfer result plus a positive source safety-gating mechanism.** PR #26 remains draft/unmerged.
