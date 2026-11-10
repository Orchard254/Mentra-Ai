# Mentra V46 — prospective pairwise-verifier feedback for native factor learning

**Date:** 2026-11-10. Branch `research/concept-formation-v1-2026-11-09`, PR #26 **draft/unmerged**, base `research/foundation-v1-2026-11-06`. Research-only additive files. Preserve all V0.45–V45 frozen outcomes, protocols, and thresholds. **No reserved fresh seed is to be run until this protocol, executable code, and focused tests are committed and read back byte-identically from GitHub.**

## Why this is the next test

V45's native rank-4 QKV factor learner failed forward transfer (AGENT-pretrained source completed 0/5 six-task chains), scratch completed 1/5; no single layer group was causally localized. V46 asks whether **new trusted pairwise factor-equivalence feedback** improves an otherwise unchanged action-ID objective without supplying the absolute value of the factor. This is extra, highly structured, *teacher-supervised* information: each query says whether two known training sentences share the same binary state along a **teacher-specified factor index** (0 voice, 1 verb parity, 2 negation, 3 tense). It is not unsupervised concept discovery, natural-language understanding, GPT mechanism replication, or zero-cost feedback.

## Locked protocol and arms

Original `MentraLM` architecture (one native Transformer block, d=24, 2 heads, rank-4 QKV LoRA, position-free four-channel head) is not modified. Old AGENT source pretraining uses **200 steps x32**, **256 unique train +96 validation examples**, >=92/96 final validation and 2 consecutive >=95% checkpoints for qualification. Native+old route weights must remain immutable during factor work, and no old labels can enter new gradients.

Factor learner uses **512** involutive intervention triples, balanced across four named actions, **300 AdamW steps x64**, LR=.012, exactly the V44 action loss; no hyperparameter search after fresh. Add **512** teacher-verified pair-equivalence answers, precisely 64 same and 64 different per factor. All pairs are derived only from the 256 original train rows, never validation/test. The objective adds one `softplus(-4 * target_sign * factor_value_a * factor_value_b)` mean each step. The teacher does not reveal either absolute state bit; factor index and equality bit *are* privileged labels. Feedback draws reuse exactly the same minibatch indices as the action triples and are paired by index only for reproducibility.

Predeclared six arms:

1. `source_feedback`: AGENT-pretrained native + rank-4 LoRA, action+truthful equivalence.
2. `scratch_feedback`: original-initialized native + rank-4 LoRA, same action+equivalence and minibatches.
3. `source_head_feedback`: pretrained native + rank-0 head-only, same action+equivalence.
4. `source_scrambled_feedback`: pretrained native + rank-4, equality bits independently shuffled within factor while preserving 50:50 balance; retains identical query count.
5. `source_action_only`: pretrained native + rank-4 with same 512 verifier answers *available but not used in loss*.
6. `scratch_action_only`: scratch native + rank-4, same no-feedback control.

**Split gate:** held out of *new factor training* (all action triple endpoints and verifier pair endpoints) are factor configurations `0000`, `0111`, `1011`, `1100` in `(voice, verb_parity, negation, past)` order; all four single-bit interventions retain training coverage among the other 12 states. These patterns **are not withheld from AGENT pretraining** or input vocabulary. Original actor/patient **pair groups** remain disjoint across train, validation and test. Report both ordinary heldout noun-pair performance and the heldout-state subset, with coverage. Four heldout states are selected to balance values of each factor, unlike a degenerate subset with constant factor bits.

**Development seeds:** 64701, 64702, 64703. **Reserved fresh seeds:** 64801, 64802, 64803, 64804, 64805. Do not inspect, replace, tune on, retry, or discard fresh seeds before prospective lock. Full fresh plan: five seeds x six arms = **30 arm records** and **180 task-stage results**. Run one full experiment per seed; exact source/test/prereg Git blob SHA must be checked against tested bytes first. If development reveals any flaw, amend protocol and re-lock *before fresh*, preserving all preliminary evidence; never silently reuse the reserved seeds.

## Outcome gates — measured, not assumed

- **Integrity:** all focused tests pass with real repository imports, source and initial digests unchanged, no fresh seed missing, no leakage of forbidden factor states into either feedback pool, all supervised labels balanced and audited; repository-wide CI status stated separately.
- **Primary representation transfer:** among qualified sources, `source_feedback` must achieve full coverage and >=122/128 right on **all six tasks** in at least **4/5** seeds, plus >=95% correct out of all **3,200 possible new-task heldout cases**, not just answered cases. If source qualification is below 5/5, full certification fails even if some downstream results look promising.
- **Verifier benefit:** compare `source_feedback` against `source_action_only` **and** `scratch_feedback` on paired seeds, report individual wins/losses/ties, chain acquisition, full-denominator accuracy, heldout-state factor recovery, conditional accuracy and coverage. A larger feedback budget cannot be reported as cost savings; no optimizer-step reduction is built into V46. A benefit with equivalent compute is **not** established because the feedback arms make additional forward passes.
- **Negative control:** scrambled labels must not be silently treated as truthful. Report its results regardless of direction; if it performs similarly to true labels, claim **NO_SPECIFIC_VERIFIER_SIGNAL_ADVANTAGE**, not insight.
- **Retention:** original old AGENT source and original route must have unchanged hashes and exactly unchanged old heldout correct predictions. This is only structural preservation (unchanged old inference path), **not shared-plasticity no-forgetting**.
- **Outside-family rejection:** enumerate all 16 binary factor patterns and charge **16 extra teacher truth-table labels** for the non-affine conjunction control `neg AND past`; the engineered affine GF(2) learner must refuse it (not falsely advertise universal rules). This control uses oracle features and cannot prove learned non-affine rejection.
- **Costs:** per seed old pretraining 6,400 old-label presentations, 512 unique action IDs, 512 unique verifier equality labels (zero *used* for action-only arms), 300x64 =19,200 action-labelled optimizer presentations per arm, plus up to 19,200 verifier-pair presentations in feedback arms and up to 48 additional new-task-law teacher labels per arm. Charge 16 extra truth-table teacher labels for out-of-family audit. Include parameter slots, wall/process CPU time, unique requests separately from repeated minibatch presentations, and original source-pretraining expense for every source arm; do not compare scratch against source without this distinction.

**Status at preregistration:** V46 code and 11 focused *preflight* tests are constructed; those local tests used stand-in classes reproducing the current sentence/intervention interfaces, so **full native integration remains unverified**. No V46 developmental or fresh training result, transfer pass, superiority claim, or model release exists at this point. PR #26 stays draft and unmerged.
