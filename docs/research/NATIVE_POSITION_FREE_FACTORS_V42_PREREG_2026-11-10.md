# Mentra V42 prospective protocol — position-agnostic factor sidecar and trusted re-grounding

**2026-11-10. Locked before reserved V42 seeds.** Use branch research/concept-formation-v1-2026-11-09 on draft/unmerged PR #26. Do not change frozen Foundation thresholds, original model, prior adjudications or checkpoints.

## Question and mechanism

V41 required factor-specific token positions and a second native Transformer for retention. V42 attaches a 1,213-parameter neural factor sidecar to the same frozen native MentraLM and old AGENT route. Factor attention spans all seven non-query input positions; trainable token-identity residual and shortcut embeddings let it recover factors even if the source representation discards them. No exact factor positions or factor-bit targets enter the factor learning loss. Action IDs 0–3 and the binary-toggle assumption ARE provided by the synthetic teacher. Success does not demonstrate semantic understanding inside the old Transformer, and the bypass might carry the entire solution.

Rule combination deliberately searches an engineered 32-member affine GF(2) family of four binary factors plus constant. It selects eight distinct factor configurations with five independent augmented GF(2) rows, and asks exactly eight current-task teacher labels per rule. The other eight distinct configurations have inputs available but **no task labels**; evaluation uses unseen ordered noun pairs. This is a symbolic affine/parity learner, NOT a neural operator-discovery result. Six externally indexed tasks: AGENT, PATIENT, NEGATION_SWITCH, VERB_SWITCH, TEMPORAL_XOR, COMPOSED_XOR. A teacher-only negative (negative AND past) lies outside the affine family and must be rejected.

## Seeds, arms and budgets

Already inspected development seeds: 62101,62102,62103; these are not fresh. Reserved five independently initialized fresh seeds: **62201,62202,62203,62204,62205**. No replacement, rerun for seed selection, hyperparameter change or cherry picking. Each seed has 256 train, 96 validation and 128 test sentence rows with disjoint directed noun pairs; all factor states appear in inputs but only eight are task-labelled per law. Pretrain the AGENT native source 200 AdamW steps x32 prior-label presentations (6,400). Action-factor training uses 512 supervised action-ID triplets (1,536 before/after/second-action sequence views) and 300 AdamW steps x64 minibatch presentations (19,200). Verb action ID 1 changes token ID +1 modulo 4, so two applications restore verb PARITY but not necessarily verb token identity. All six laws use 6x8=48 current teacher labels total and ZERO task-rule gradient steps via explicit hypothesis elimination.

Arms fixed in advance:
1. pretrained_sidecar: one frozen AGENT native base and route with a new 1,213-parameter all-position factor sidecar.
2. scratch_sidecar: identical sidecar and action/task label budgets, but its native initialization has NOT learned AGENT. Prior source training is not charged as scratch acquisition even though the harness trains a separate source for the other arms.
3. frozen_head_only: freeze original native, no trainable residual or token-identity skip; train native-output head/position weights only.
4. scrambled_actions: same as primary but train against intentionally shuffled action IDs.
5. oracle_features: privileged true four-factor bits supplied by researcher, no factor training, upper bound only.

An explicit support whitelist learned from observed triplets must refuse unknown token 31 in a verb position, not guess. This is not autonomous novelty detection.

## Drift and feedback

After acquisition, invert the meaning of existing polarity token IDs 4 and 5 at evaluation without revealing the change. Record the expected *no-new-evidence* safety failure on three affected skills: NEGATION_SWITCH, TEMPORAL_XOR, COMPOSED_XOR. Then supply precisely **four new trustworthy validation-pair answers**: two AGENT and two NEGATION_SWITCH, none from the two XOR tasks. Infer a unique flip of one latent factor compatible with all probes; refuse when ambiguous. Apply that correction and report test accuracy and all labels consumed. This works only for coherent single-factor meaning inversion with truthful feedback.

## Prospectively locked gates

A. INTEGRITY: before reserved seeds, remotely fetch source and test blobs listed below and this prereg; verify all hashes and 17/17 scoped local tests. Run same tests after fresh. If any mismatch, do not evaluate reserved seeds. Original repository-wide CI is NOT implied.

B. SOURCE/RETENTION: old AGENT source must score at least 122/128 on each seed. Primary native and old route hashes unchanged and no earlier task label replay in later gradients, zero lost old correct answers, and zero duplicate full native copies.

C. ACQUISITION: >=4/5 fresh seeds must score >=122/128 with full test coverage on EACH of six tasks. Report aggregate five-new-task right/3200 and covered/3200 separately.

D. FACTOR STATES: in >=4/5 seeds all four factor channels must recover every heldout state up to separately chosen binary channel sign (post-hoc evaluator alignment only). Unknown token guard must refuse in all five.

E. LABELLED VERSUS UNLABELLED STATES: for each mastered law report eight current teacher labels, eight distinct heldout configurations without task labels, and a strict eight-state lookup/memorization comparator. Do not claim genuinely unobserved factor inputs because all 16 states are seen without task labels.

F. DRIFT: without feedback report the failure. With four trusted probe labels require >=95% correct for each of three affected skills on >=4/5 fresh seeds, with a unique factor revision. Ambiguous feedback must abstain.

G. OUT-OF-CLASS NEGATIVE: AND case must be refused as non-affine, otherwise scientific-scope gate fails.

H. SCRATCH COMPARISON: only call AGENT pretraining an improvement if the primary strictly beats matched scratch in at least 4/5 seeds. Ties yield NO FORWARD TRANSFER ADVANTAGE. Count source pretraining in total cost.

I. COST HONESTY: per primary seed 256 unique old training labels (+96 validation), 200x32=6400 source presentations, 512 supervised action triplets, 300x64=19200 factor presentations, 48 new task labels and zero optimizer steps on current task rules. There are 1,213 new sidecar parameters. No claim of fixed model capacity, faster general learning, unbounded concepts or fully native neural rule invention.

## Exact Git blob locks before fresh

- mentra/native_factor_sidecar.py = 0a2d90dc24689691074e65852d21c5544689c146
- tests/test_native_factor_sidecar.py = 1a6dd77aa7190cacc6ef0d522bd9cc3e1d90c2a2
- original mentra/model.py = ccd3fa1e626a4438bfa4b4417a3b61a0608731ed
- mentra/native_relational_chain.py = c0a01d17c0fa1a23eeea762081b0f8932aad4616
- mentra/native_intervention_factors.py = f80c17a8bc971a841eee040618ee906492041ceb
- mentra/factor_transfer.py = b953eeca0c9bf70c76d8b9ef80d7763b781ccaa6

**Already inspected development (NOT confirmation):** primary and scratch both 3/3 full six-skill chains, 1,920/1,920 new correct and zero old loss. Frozen-head-only 128 correct of 128 covered (out of 1,920 possible), zero mastered chains; scrambled-action zero answered coverage; privileged oracle 3/3. Swapping known polarity meanings: 0/384 affected correct per seed without new trusted labels, then 384/384 after exactly four probes in each of three development seeds. AND refused 3/3. Raw final development JSON SHA-256 ea33c5f365932d02dcf93bf0913343bed6550ae30f00b88eea4e6611daadca43. A mistaken token-level reversibility assertion in tests was corrected to restore factor parity before fresh. The tested source and factor loss were not altered by that test correction.

Public seeds, fixed synthetic interventions and grammar, no external sealed benchmark. Report failures honestly; PR remains draft/unmerged.