# Mentra V19 — rare neural operator certification (fresh adjudication, 2026-11-10)

**Verdict:** `BOUNDED_RARE_SKILL_DISCRIMINATION_PASS_WITH_NO_ADVANTAGE_OVER_EQUAL_CONTEXT_VALIDATION_AND_FAILED_COHERENT_TRUST`. Research-only. Draft PR #26 stays open and unmerged. V17/V18 and Foundation V1 scientific verdicts remain unchanged.

## Evidence timing and provenance

GitHub remote preregistration lock `NATIVE_RARE_OPERATOR_CERT_V19_REMOTE_PREREG_LOCK_2026-11-10.md` was committed and read back as commit `9e2c000e336a4f26e0ee3374b8683328a5de34f9` **before** executing any reserved fresh seed. Local pre-scored learner/study/tests matched the SHA-256 hashes recorded there both before and after. Development seeds 41101–41103 were inspected before locking. Exactly **five fresh independent native neural seeds** `41201–41205`, eight possible rare contexts, seven fixed cases and four equal-label policies produced **1,120/1,120 scored trial decisions**. Eight context variants within one seed share its model and are NOT independent neural replications. No post-fresh selection or tuning. Local isolated Python 3.13.5 / torch 2.10.0+cpu suite **270/270 passed** before and after; original full-repository CI was not run.

**GitHub publication boundary:** The full new V19 learner, experiment runner, 20 tests, 10,776-byte local protocol and 1,934,048-byte raw results are supplied in the conversation evidence ZIP; they have **not** been committed to their normal GitHub source paths. This remote file and prereg lock are a descriptive record, **not** a verified executable code push. See the prereg lock for all three exact executable hashes and the full local protocol hash. The old Mentra model and V14–V18 code remain untouched.

## Fresh results — full-skill certification (40 tasks per case/policy)

| Condition | Targeted contrastive | Uniform random | General Hamming diversity | Equally informed context-stratified |
|---|---:|---:|---:|---:|
| Identical learned task (correct certifications) | **40/40** | 0/40 | 5/40 | **40/40** |
| Single rare exception (wrong certifications) | **0/40** | 0/40 | 0/40 | **0/40** |
| Two rare exceptions (wrong certifications) | 0/40 | 0/40 | 0/40 | 0/40 |
| Entirely different operator (wrong certifications) | 0/40 | 0/40 | 0/40 | 0/40 |
| Single false teacher witness, true old skill | 0/40; all **wrongly refused** | same | same | same |
| Coherently false teacher labels, rare physical change | **40/40 WRONG** | 0/40 (abstained) | **7/40 WRONG** | **40/40 WRONG** |
| Skill changes only after last verification | **40/40 WRONG** | **1/40 WRONG** | **4/40 WRONG** | **40/40 WRONG** |

All four policies used **exactly eight** witness teacher labels per trial; ordinary current-task evidence was 20 training +4 validation labels. All use the *same* whole-domain consensus rule: accept only when the frozen neural operator is the **only** surviving member of the researcher's fixed nine-hypothesis library. This means random/diverse refusal on valid tasks is legitimate uncertainty, not zero conditional prediction accuracy. On identical tasks, targeted and stratified each answered **640/640 heldout**; uniform still gave **450/450 correct selective predictions** (450/640 coverage), Hamming diversity **512/512** (512/640 coverage). In single-rare tasks uniform gave 86/86 correct selective predictions, diverse 20/20, and targeted/stratified refused all old routes after seeing counterexamples.

**Empirical-only certification would be unsafe:** accepting merely because the eight probe labels matched, without checking surviving hypotheses, would have incorrectly certified **9/40 single-rare tasks** with uniform random and **2/40** with Hamming diversity. Full-hypothesis consensus prevented these failures under the engineered family.

**Active superiority is NOT supported:** equally informed nonadaptive context-stratified validation tied targeted on all five independent model seeds in truthful acceptance and rejection, at an identical label budget. All five independent paired comparisons are ties; no meaningful sign test is possible. Targeted beats weaker controls in full coverage under the *known engineered rare-context hypothesis family*, not general sample efficiency.

## Critical retained failure

Even with targeted verification, coordinated dishonest teacher feedback made **40/40** changed skills falsely certified; change after the last check also made **40/40** falsely certified, mirrored exactly by strong stratified validation. Each condition created **160 confidently wrong heldout predictions** per policy among 640 answered (4/16 per task), or **320 wrong predictions across the two negative controls** per targeted/structured arm. A single false witness caused all methods to unnecessarily refuse 40/40 valid tasks. No current method authenticates the teacher or forecasts unobserved future drift.

## Genuine native model and costs

Actual PyTorch `MentraLM` OR source and gradient-trained frozen `TinyOperator` XOR expert both achieved **64/64 all-state accuracy on all five new seeds**. The XOR expert in seed **41201** exhausted 120 steps without passing the older two-consecutive train+validation-checkpoint streak, despite its final 64/64 score. This conservative certification-gate failure is disclosed and must not be recast as a verified early-stop mastery pass.

One native source (8,232 trainable parameters) and one 42-param XOR expert were trained **once per seed** and frozen, not once per trial. Shared source: **5×80×32 = 12,800** supervised presentations. Shared XOR experts: (120+90+100+90+100)×16 = **8,000** presentations. Total source+prior expert **20,800** supervised batch presentations. Each of the four policies separately consumed **2,240 witness label answers +6,720 current-task ordinary label checks =8,960** per policy, **35,840 uses** across all counterfactual decisions. These are repeated scored tasks, not 35,840 independent physical observations. No optimizer updates to old weights or old-label rehearsal during V19 certification.

## Reproducibility and scope

Complete local raw JSON: **1,934,048 bytes**, SHA-256 `58681aadaf2bad18590c0c9e2786184fb6c1a1c8731c61601ab0e29ec1d29020`. Local compact derivative SHA-256 `a2bae704e1b18e27209fca6b0f818e29e4ab9d42baad7a3b04bd6a17e637964d`. Downloadable ZIP with source, dependencies, tests, prereg, raw results and logs: SHA-256 `effbefe8523b6cd84f8577087f0b8f32fa8b63a2a5b99838a335c5a7ff6fa963`. Exact raw results are **not** in GitHub. Deterministic reruns are replays, not fresh independent replication.

**Scientific limit:** The rare guard bits (3,4,5) and nine candidate functions are supplied by the study designer; the data partitions deliberately hide the rare context from ordinary training but make it probeable. These tests do not discover unknown rare features, independently derive physical meaning, invent new operators or demonstrate full lifelong neural learning. V19 does not train a replacement new-skill model; it examines promotion/reuse of an existing frozen neural expert. No extra threshold or owner gate modifications. Next test should use unknown exceptions and sources independently verified outside this hand-engineered nine-hypothesis class, followed by integrated multi-skill retention under end-to-end cost accounting.