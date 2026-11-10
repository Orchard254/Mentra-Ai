# V46 native development: integration passes; pretrained transfer still fails

PR #26 remains draft/unmerged. Base inspected: `a45f5d3763634bc736c8ff7528f381e0db3ce6d9`. This is new **development-only** evidence for the existing locked V46 implementation. No reserved seeds were evaluated; no frozen Foundation/V45 verdicts or V46 executable/protocol blobs were changed.

## Integration and scope

Authenticated repository reads recovered 14 exact files, including the native model, real package initializer/tokenizer, graph dependency, V46 source, tests, preregistration, workflow and preflight. All 14 bytes match GitHub Git-blob hashes. Direct private Git clone lacked credentials, so this was an exact dependency subset, **not a full repository checkout or full-repository CI**. No stand-ins or reconstructed native model were used.

The existing preflight passed all six locked blobs, 11 focused tests, disjoint actor/patient splits, excluded factor-state checks, all six real-native two-step smoke arms, frozen source/route invariants, and the engineered non-affine refusal control. Four added diagnostic tests pass as well: **15/15 scoped tests**. A paired two-step regression verifies that observation preserves stage outcomes, factor audits and heldout-state scores. Python 3.12.14; PyTorch 2.15.0+cpu; two Torch threads.

The missing graph import diagnosed in the earlier V45 archive is **not a GitHub repository defect**: the dependency exists here. No import workaround was copied into the PR.

## Results: original six arms, full declared development budget

Seeds 64701, 64702, 64703; source 200 x32, factor 300 x64; all three sources qualified. Each row has 1,920 possible new-task predictions and three six-task chains.

| Arm | Correct / answered / possible | Complete chains |
|---|---:|---:|
| source_feedback | 0 / 0 / 1,920 | 0/3 |
| scratch_feedback | 1,920 / 1,920 / 1,920 | 3/3 |
| source_head_feedback | 0 / 0 / 1,920 | 0/3 |
| source_scrambled_feedback | 0 / 0 / 1,920 | 0/3 |
| source_action_only | 192 / 256 / 1,920 | 0/3 |
| scratch_action_only | 1,664 / 1,664 / 1,920 | 2/3 |

Feedback improves scratch by 256 correct requested answers (one paired win, two ties). It does not improve pretrained performance: two ties and one loss versus source_action_only, and three losses versus scratch_feedback. True and scrambled source feedback both produce zero coverage, so **NO_SPECIFIC_VERIFIER_SIGNAL_ADVANTAGE for the pretrained model**. These are three reused development seeds, not fresh confirmation or statistical superiority evidence.

Old AGENT predictions remain 384/384 and old source/route digests remain unchanged. This is frozen inference-path isolation, not shared-plasticity retention. Full raw records, stages, heldout-subset audits, costs and telemetry accompany this report.

## Why the native model still struggles

V46 already addresses the earlier V45 verb-family ambiguity: its teacher queries cross verb groups {0,1}/{2,3}. Development pools contain 68, 69 and 64 such verb-feedback records respectively. The earlier action-only counterexample must **not** be presented as proof that V46 lacks cross-family information.

The remaining observed failure is feature collapse after AGENT pretraining. In source_feedback seed 64701, training-channel standard deviations are approximately **0.9961, 0.00120, 0.00246, 0.00064** (voice, verb parity, negation, tense); heldout factor audit is **128, 66, 65, 74 out of 128**. All three source_feedback runs retain accurate voice while the other channels remain weak. Scratch_feedback recovers every factor on all 128 test rows for each seed. These observations establish a pretrained learning failure under this objective, not irreversible information loss or localization to a particular layer. The downstream exact affine solver cannot form reliable rules from the weak channels and abstains.

## Resource-accounting defect and non-invasive correction

Locked V46 labels pool length as `distinct_*`, and labels all feedback records as used even in a short run. Actual development action pools have **318, 296, 325 distinct ordered requests**, not 512. Feedback pools have **511, 512, 512 distinct ordered requests**. There are still 512 sampled records in each pool and 19,200 minibatch presentations per arm; duplication does not refund actual requests or compute. An unordered-pair accounting would be a different definition; this audit explicitly counts ordered requests.

The additive diagnostic reports sampled records, distinct requests, visited records and actually visited distinct requests separately. Action-only arms report zero feedback requests used. At 300 steps all 512 indices were visited; at two steps at most 128 can be visited, so the preflight's legacy 512-used field is not literal observed usage. Original fields/results are preserved for provenance; `audited_pool_accounting` is the corrected interpretation. This defect must be amended and re-locked before any fresh run, rather than silently editing the historical protocol or reusing reserved seeds.

## Added implementation

`scripts/diagnose_native_v46.py` wraps unchanged V46 training, retains each arm only to observe final channel statistics, and reconstructs the existing minibatch-index stream for accounting. Its training entry point rejects any seed outside the three declared development seeds. `tests/test_native_v46_diagnostics.py` tests seed guarding, duplicates, cross-family supervision and observation invariance. No model architecture, optimizer, random initialization or training loss changes.

Run from repository root:

```bash
python scripts/preflight_native_v46_local.py --output artifacts/v46_native_preflight_local.json
python -m unittest discover -s tests -p 'test_native_v46_diagnostics.py' -v
python scripts/diagnose_native_v46.py --output artifacts/v46_native_development_diagnostic.json
```

## CI and next step

No inline review threads were returned for PR #26 at inspection. The current base commit returned no combined-status entries or PR-event workflow runs. Historical push run 42834604881 remains failed; check-annotation access is unavailable, so its infrastructure root cause remains unknown. Local native passing evidence is not a GitHub Actions success.

Next hypothesis: measure factor readability and gradient accessibility at fixed source-training checkpoints, then test a representation-preserving objective under matched resources. Do not substitute arbitrary adapter/rank sweeps for localization. Preserve the negative result and the existing reserved seeds. These synthetic sentences, supplied factor IDs/equality bits, original-pretraining exposure to heldout factor configurations, sign-optimized audit metrics and engineered affine solver do not establish open-language understanding, unsupervised semantics, cumulative efficiency or Foundation certification.
