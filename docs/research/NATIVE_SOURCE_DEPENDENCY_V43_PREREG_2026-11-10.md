# Mentra V43 — source qualification and representation-dependency ablation

**2026-11-10. Prospective fresh-seed protocol.** Commit this protocol and exact source/test Git blob hashes to the draft/unmerged `research/concept-formation-v1-2026-11-09` PR #26 before scoring the reserved seeds. Never alter V42 raw records/verdict or Foundation thresholds. Development has already been examined, but fresh seeds below have not.

## Question

V42's successful compact 1,213-parameter factor sidecar combines frozen native Mentra Transformer features with **a newly trained token-identity shortcut**. V42 did not show that its old pretrained Transformer contributed. This study tests (a) validation-only **source qualification** as a fail-closed precondition for reuse, and (b) whether true factor recovery and six-law composition depends on the native path rather than the shortcut. It is synthetic controlled mechanism attribution, not autonomous semantics or a proof of neural forward transfer.

## Five fixed arms and controls

1. **gated_pretrained**: If the old AGENT source has >=92/96 validation answers correct AND first stable two-consecutive >=95% validation mastery checkpoint at or before step 200, only then permit full sidecar learning. Otherwise refuse with `ABSTAIN_SOURCE_UNQUALIFIED`, allocate 0 factor-training steps and answer 0 later tasks. This decision MUST NOT use the old heldout test.
2. **ungated_pretrained**: the same full V42 sidecar (native residual + 32×8 token shortcut) trained regardless of the source gate; diagnostic only. On qualified models, reuse exact same trained result as gated policy rather than running another independent learner.
3. **skip_only**: disable gradients and forward contributions of the native route and token-delta residual. The factor loss trains only the token-identity pathway and bias. This explicitly measures source-representation *non-dependence*.
4. **native_only**: zero and freeze the token-identity shortcut, keep learnable native token delta, pooled native projection, and bias. Original pretrained native remains frozen. This explicitly tests ability to use actual native information alone.
5. **scratch_full**: full sidecar with a randomly initialized frozen native Transformer, no prior AGENT pretraining, same intervention supervision and current-task labels. A matched new-learning control; it does not retain a prior AGENT skill.

All arms use the *same* 512 distinct intervention-ID-supervised triples per seed (4 known action IDs each toggling one unknown binary factor), factor loss and **300 AdamW steps ×64 intervention presentations**. No task teacher labels or direct true factor bits enter factor optimization. The same affine GF(2) library enumerates 32 candidate functions and selects a unique rule from at most eight teacher-labelled factor-state configurations per skill. The six synthetic task laws and 128 per-skill heldout ordered-noun-pair examples are fixed as in V42. Old source training uses **200 AdamW steps ×32 presentations** with 256 distinct old training labels and 96 validation labels. No old source labels enter later optimization. Full original `MentraLM` remains unchanged and is never cloned for the factor sidecar. Structural freeze—not shared-weight consolidation—protects old skills.

## Registered seeds, split rules and prohibited tuning

Development seeds **62301, 62302, 62303** were run before this fresh protocol; reserved fresh seeds **62401–62405** remain untouched. Per-seed train/validation/test ordered noun pairs are disjoint. Source validation is **the only source reuse gate**. Source heldout accuracy is reported as independent audit, not a decision input. Full results on every reserved seed are recorded, even if source qualification fails. Do not rerun dropped seeds, tune hyperparameters, substitute samples, or reinterpret 0 coverage as 0% scored accuracy after seeing fresh results. If infrastructure interrupts, record the deviation and distinguish any restarted run from independent replication.

## Prospective decision gates

1. **Integrity:** 10 focused local tests pass before/after; exact Git blob hashes of new source, tests, protocol and frozen `mentra/model.py` checked back from GitHub before fresh; five distinct seeds, 25 policy-arm records, complete per-task stage records on every trained arm, read-only evidence verifier success. Original full-repo CI status separately reported.
2. **Fail-closed source gate:** 5/5 decisions use both >=92/96 source validation and stable two-checkpoint mastery. Any unqualified source must have no gated sidecar training, no emitted new-task answers and no claim of retained mastery. Never override with 128 heldout test. If all five qualify, gate operation is only a unit-tested mechanism—not evidence it correctly refused a real failed source.
3. **Representation dependency:** do not claim prior native knowledge helps unless *native_only* masters all six laws in >=4/5 seeds and materially exceeds *skip_only* under equal intervention labels and fixed steps. If skip-only is >= full pretrained, label the native-transfer benefit **NOT DEMONSTRATED** even if full sidecar masters all chains.
4. **Bounded acquisition:** report full-chain >=95% test correctness AND full coverage per skill; to claim bounded success, gated_pretrained must achieve >=4/5 complete chains. Abstained cases reduce coverage, not conditional accuracy. Do not automatically disqualify a policy when it correctly abstains on an unqualified source, but **full end-to-end qualification+acquisition success** requires all five sources validated and >=4/5 chains.
5. **Scratch and cost:** no transfer/sample-efficiency claim unless pretrained outperforms matched scratch on >=4/5 individual fresh seeds at exactly equal 512 action triples /300 factor steps; subtract the old source's 200×32 gradient presentations and 256 old labels only in marginal cost, never cumulative. If scratch matches or wins, forward-transfer efficiency FAIL.
6. **Retention:** old native and AGENT route digests unchanged throughout; zero previously correct old-task answers lost (by structural freezing), zero old labels replayed. Not a fixed-capacity shared-native learner.
7. **Scientific limitation:** Stable named binary toggle interventions, human-selected six symbolic rules, and finite affine hypothesis class are supplied. No open-vocabulary understanding, true operator discovery, semantic-drift detection without trusted evidence, or independent external sealed benchmark is claimed.

## Inspected DEVELOPMENT result (three seeds, not prospective)

All three sources met validation and old-test source qualification. Full gated/ungated, shortcut-only and scratch full each achieved **3/3 complete chains, 1,920/1,920 new-skill heldout correct/covered**. Native-only achieved **0/3 chains and 0/1,920 coverage**, having failed to recover three factors on these seeds; this is abstention, not measured zero scored accuracy. This strongly suggests the V42 token-identity shortcut carries the learned factor representations. Development tests **10/10 pass**. Development raw SHA-256: `750f09b9f07accd240307a0d6ae643855c5cea6173f9a0ac90a78b85fd03dc18`.

Full fresh runs must be published without changing these gates; earlier V42 failures remain unchanged. Keep research PR #26 draft/unmerged.
