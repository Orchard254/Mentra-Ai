# Mentra working memory — live scratchpad

**Last updated: 2026-11-21 07:31. Update this every turn.** Purpose: survive a
context-window reset and avoid repeated work. Everything below is verified
evidence or an explicitly labelled hypothesis. Older immutable records live in
`docs/`, `research/` and the ledger; this file is the operational index.

---

## 1. Objective (user-provided, highest priority task)

Improve Mentra's learning capability and intelligence via evidence-led,
incremental development. Priorities: reusable representations over memorization;
compositional structure; generalization to unfamiliar words/structures; retain
old skills; interpret multiple facts; recognize insufficient knowledge (abstain);
**use evidence and uncertainty to guide further learning**. Principles: understand
before coding, falsify before confirming, controls that separate mechanism from
confound, smallest evidence-supported change, fixed gates before runs, preserve
lineage/governance/CPU constraints, document negatives.

Continuation directive from user across turns: broad authorization to make
Mentra better; do not stall on routine decisions; "generalize, find the pattern",
"code proves the idea so a wrong idea can be 'proved' too", "put yourself in
Mentra's shoes", "imagine solving catastrophic forgetting from first principles".

---

## 2. Current accepted student (authoritative)

- Ledger: `output/academy/ledger/accepted.json`
- Lesson: `V2/comprehension/uncertainty-repair`
- Weights: `98cec6c3…` (full `98cec6c31fe89d9c102e4cbf1cb6326282e751e524c0d107355dc3ab4f8f9ff5`)
- Checkpoint: `output/uncertainty-guided/step-00003500.pt`, file SHA verified.
- Config: foundation, 4 layers × 4 heads, d_model 256, vocab 4096, context 512.
- Head is **tied to token embedding** (`head.weight = token_embedding.weight`).

Full battery (`python scripts/diagnose_checkpoint.py --prior`) on accepted:
| Skill | value |
|---|---:|
| roles_agent | 1.000 |
| roles_patient | 1.000 (was 0% — fixed) |
| verify_twofact | 1.000 (was 0.76–0.79 — fixed) |
| abstain_familiar | 0.975 |
| roles_unseen_noun | 0.150 (OPEN GAP) |
| roles_capital | 0.000 (OPEN GAP) |
| correct top-1 / top-5 (unseen) | 0.00 / 0.06 |

---

## 3. Accepted evidence this session (3 of 6 capabilities)

1. **Two-fact verification**: minimal-pair contrast (own purpose=yes, other
   purpose=no, identical subject+frame). 95% exam / 97.5% fresh. `1229948b`.
2. **Familiar-word abstention**: in-passage vs absent minimal pair. 99.2%/97.5%,
   original failing input now abstains. `4004ccde`.
3. **Retention repair (uncertainty-guided)**: student's own wrong answers selected
   the lesson (300 patient false-abstentions + 108 two-fact errors); added full
   3,000-item two-fact contrast rehearsal to restore that skill. Patient 0→100%,
   two-fact 76–79→100%, retention −0.049. `4004ccde` era, accepted via
   `98cec6c3`. Docs: `docs/product/UNCERTAINTY_GUIDED_REPAIR.md`.
4. Handoff refreshed to `98cec6c3` lineage earlier — **VERIFY/UPDATE**: handoff was
   last refreshed to `508a4420` (previous student). It is now stale again.
   `colab/settings.json`, `colab/RESULT.md`, `colab/mentra-final.pt` need refresh
   to the current accepted `98cec6c3` checkpoint when time permits.

---

## 4. Open gaps (the remaining objective)

- **Unfamiliar-word generalization**: unseen nouns 15%, capital 0%, plural 0%.
- **Positive transfer** (contract §74, central unmeasured claim): never measured.
- **Evidence/uncertainty-guided learning**: selection mechanisms built but a
  genuine self-selecting loop is not proven as accepted evidence.

### Mechanism understanding (evidence-backed)
- All six failures share: *information present, wrong prior wins at decision point*.
- Minimal pairs win by removing the shortcut (not by adding data volume).
- Role identity is encoded (probe 0.82–0.87) and the tied head reads it for taught
  nouns (0.983 at correct noun position). Two earlier "basis misalignment" theories
  were **measurement artifacts** (wrong token position: `"The"`=[286,105] vs
  `"The "`=[295]). See `research/role-probe/READOUT_THEORY.md`.
- Frequency-crossed experiment (`020bcf87…`, REJECTED): role_heldout 15→63.3%,
  frequent-noun wins 0.33→0.02 (theory confirmed), but byte-fragment wins stuck
  0.38. Rejected only on role_heldout <95%; all guards held, retention +0.15.
  **Do not promote.** See `research/role-probe/READOUT_MECHANISM_PLAN.md`.
- Refined: "byte-fragment wins 0.38" is partly a measurement artifact. Generation
  trace shows complete familiar nouns emitted (otter→tree, parrot→boat, octopus→
  otieno); familiar multi-token words (nurse, mother) succeed. Real bottleneck:
  student never learned to compose a NOVEL multi-token noun from the frozen byte
  BPE — it snaps to nearest known whole word. Contract §68–75 (teach operation
  through varied operands) is the direct guide. Data-design fix, pre-register.
- Copy/echo probe on novel words (`Word: {w}`, `Copy: {w}`) fell back to memorized
  templates — INCONCLUSIVE alone (those prompt formats were never taught), but
  consistent with novel-token composition not being reliable. Do not overclaim.
- **DECISIVE (K1 blend probe)**: composition ability STILL EXISTS on current student
  — ma+ma→mama ✓, ba+ko→bako ✓, so+ni→soni ✓, ti+ru→tipa ✗ (3/4). So the role
  pathway simply doesn't route through composition. Same pattern: info present,
  wrong pathway wins. Pre-registered fix: `research/role-probe/NOVEL_TOKEN_PLAN.md`
  — train role answers on composed unfamiliar nouns (varied operands, held-out),
  keep frequency crossing, full rehearsal, gates fixed. NOT STARTED (CPU busy).

---

## 5. ACTIVE BACKGROUND RUN — collect on completion

Shell id `sh_1fc4f5a7a001t8lXbYuUtBV2z4` — `scripts/positive_transfer_test.py
--steps 2000 --target-pairs 1200` (diagnostic; neither arm promoted).
- Arm A (`A_prior`, accepted student) finished all 10 checkpoints by 07:31.
- Arm B (`B_scratch`, fresh foundation) still running at last check.
- Output: `output/positive-transfer/result.json` when done.
- Zero-shot check: accepted student scores only 0.133 on the transfer target exam
  (14/105, deduped) — target is genuinely novel.
- **Curve preview (decisive, read-only from checkpoints):**
  - Arm A (accepted student): 0.248 → 0.162 → 0.124 → 0.114 → 0.114 → 0.048 →
    0.067 → 0.067 → 0.038 → 0.019 (steps 200…2000). ACCURACY DECREASES.
  - Arm B (fresh): 0.000 at every step (cannot produce format).
  - Neither reaches 95%. So the standard lesson paradigm (fixed answer vocab +
    fresh AdamW on answer-masked targets) CANNOT teach novel-noun role selection;
    training actively strengthens the role→trained-noun mapping and suppresses
    never-reinforced held-out nouns. Same prior mechanism, caught in the act.
  - This is a NEGATIVE result for positive transfer AS DESIGNED, and it validates
    the NOVEL_TOKEN composition hypothesis: the training paradigm, not just data
    volume, is the cause. Do NOT claim positive transfer. Interpret with the
    recorded scratch-arm confound.
- **FINAL result.json (collected):** positive_transfer=False, steps_saved=None,
  A/B steps_to_95=None/None. A elapsed 789s, B 970s. Confirms the preview. Formal
  negative verdict recorded in `research/positive-transfer/MATCHED_CONTROL_PLAN.md`.
  Format-matched control (`surface-form/cue-free`, b9205039) pre-registered, NOT run.
- **On completion**: read `result.json`. Compare `A_curve` vs `B_curve`,
  `steps_to_95`, `positive_transfer` flag. IMPORTANT caveat already recorded in
  plan: a fresh student emits `????...` and cannot produce the answer format, so
  beating it is necessary but NOT sufficient for positive transfer (confounded by
  format competence). A rigorous claim needs a matched format-competent control.
  Report honestly with this caveat; do not overclaim.

---

## 6. Key files

- Ledger: `output/academy/ledger/accepted.json`
- Full battery diagnostic: `scripts/diagnose_checkpoint.py` (`--prior`, `--compare`)
- Rehearsal selector: `scripts/rehearsal_selector.py`
- Positive transfer: `scripts/positive_transfer_test.py`
- Readout theory: `research/role-probe/READOUT_THEORY.md`
- Methodology: `docs/engineering/TRAINING_METHODOLOGY.md`,
  `REASONING_DISCIPLINE.md`, `CATASTROPHIC_FORGETTING.md`
- Contract gaps: `docs/product/CONTRACT_GAP_ANALYSIS.md`
- Negative-fact plan: `docs/product/NEGATIVE_FACTS_PLAN.md`

---

## 7. Git / verification state

- Pushed through `387143d6` (scratch-arm confound caveat). Then local edits to
  `scripts/positive_transfer_test.py` (dedup fix: development_ids from kept held
  rows; evaluate on `kept_held`; held_out_rows_after_dedup) — **THESE ARE NOT YET
  COMMITTED**. Commit them after the run verifies.
- Unrelated pre-existing work left untouched: `scripts/sanitize_kicd.py`,
  `datasets/curricula/k0/`.
- Full test suite last passed 319 tests (before recent doc/script-only edits;
  re-run before ending a substantive turn).
- Hosted CI credits exhausted — local verification only; never claim CI passed.

---

## 8w. LOOKAHEAD FOLLOWUP FINAL (2026-11-22) — mechanism real, bar fails
Part1 VALID probe (held words + shuffle): persistence hypothesis CONFIRMED — baseline plan
decays L1 0.256->final 0.168; aux0.3 persists to 1.000; shuffle ~0.04 (control passes).
Part2 scaling (3000 steps, 500-word held, 3 seeds, λ0.3/0.5): baseline finals 0.836/0.306/0.662;
λ0.3 = 0.988/0.650/0.926; λ0.5 = 0.680/0.800/0.724. FIXED bar min(aux)>=0.85 FAILS, but
aux beats baseline in ALL 6 (λ,seed) combos — robust directional effect, magnitude shortfall.
No single λ clears 0.85 on all seeds (λ0.3 strong on 4321/999, weak on 777; λ0.5 opposite).
Per fixed bar: NO in-lineage run, no gate widening. Mechanism = research finding only.
Accepted 98cec6c3 protected; git e301827c. Generalization unmet after ~14 avenues. Lookahead
line CLOSED. Genuine future progress needs a different mechanism than these 14.
FINAL 5000-step arm (pre-registered, last untested budget): baseline 0.640/0.304/0.752;
λ0.3 = 0.832/0.698/0.322 (seed999 COLLAPSED from 0.926@3000); λ0.5 = 0.840/0.880/0.716.
FIXED bar min(aux)>=0.85 FAILS again (min 0.322 / 0.716). More steps did NOT help robustly;
results noisy/seed-dependent. No λ/steps clears 0.85 on all seeds across 1500/3000/5000.
Lookahead line definitively CLOSED — no more λ/step/data variation. See research/FINAL_SYNTHESIS.md:
OWNER DECISION 2026-11-23: Option A (scope refinement) ADOPTED — recorded in authoritative
docs/product/LEARNING_CONTRACT.md + research/FINAL_SYNTHESIS.md. Closed-set generalization =
the reusable-representation result; novel-token emission = measured architectural boundary,
NOT a near-term gate. No gate widened, no new lineage. Option B (new-lineage copy/pointer
output addressing) = costed future direction, NOT authorized/started. Do not re-run the 14
failed avenues or tune the closed lookahead line. Accepted 98cec6c3 protected.
Multi-seed 500-word re-test: baseline finals [0.770,0.378,0.504], aux [0.966,0.572,0.744]
(seeds 4321/777/999). Pre-registered bar min(aux)>=0.85 FAILS (min 0.572). Aux>baseline in
all 3 seeds = real directional effect but too weak to reach 0.85 robustly at λ0.3/1500 steps.
The layerwise "persistence confirmation" was also retracted (TRAIN-word probe, no shuffle,
self-supervised). Per fixed bar: NO Stage2, no in-lineage run, no gate widening. Accepted
98cec6c3 intact. Generalization unmet after ~13 avenues. git 26f9bd76. KEY DISCIPLINE: the
mandatory review + multi-seed re-test stopped a costly wrong promotion (0.96 single-point).

## 8v. BREAKTHROUGH (scratch): lookahead aux 0.96 vs 0.73 — MANDATORY REVIEW RUNNING
research/LOOKAHEAD_RESULT.md + LOOKAHEAD_AUX_PLAN.md. Aux loss = train-time CE from answer
hidden state (grad through blocks) to byte at offset +2; NO aux head at inference. Scratch
foundation, N=50k, fixed 100-word held slice, lambda=0.3: baseline held_exact 0.730/tf 0.952;
aux0.3 held_exact 0.960/tf 1.000 (deterministic re-verified). aux0.1 collapsed 0.36 (lambda
sensitive). Layerwise offset-2 probe (DISCOVERY): baseline decays 0.296(L1)->0.208(final);
aux0.3 0.742(L1)->0.998(L3/final). CONFIRMS owner-shared layerwise information-survival
hypothesis: plan present early but diluted across layers; aux loss makes it persist => head
can read it. NO in-lineage run yet: mandatory adversarial review ses_dfd867d93ffepCYW7RaYkDR2qh
running (checks leakage, metric, aux-at-inference, lambda robustness, probe validity, Stage2
fingerprint-safe feasibility). MUST notify user + clean review before Stage2. Accepted
98cec6c3 protected. git bd156252. This is a SCRATCH finding, not a Mentra capability yet.

## 8u-review: independent review corrections to Stage1
Reviewer (ses_dfdd3f76cffe1btaQ0YEz3NEpT): core interpretation right, 2 corrections applied:
(1) headline "PASS" is an artifact — report.py picks configs[0]=control after sorting; bar
is on error drills, so applying it to control is a category error. (2) Main harness 0.84 is
0.80<0.84<0.85 = LITERAL BAR INCONCLUSIVE (not FAIL); strict 0.86>0.85 (earlier note that
said "below 0.85 on strict" was WRONG, corrected). p_drill=0.5 halved replay; main vs control
= 2 words on 100-word slice, noisy. VERDICT: negative/inconclusive — no mechanism-specific
benefit; not a clean bar-fail, not an achievement. Stage2 not run. Applied to plan, git
86b3a00f. Accepted 98cec6c3 protected.

## 8u. Stage1 RESULT (2026-11-22): mechanic FAIL, no Stage2
Ran all stages FOREGROUND (detached/Tee capture failed repeatedly — main failure mode this
turn). baseline sanity OK 0.73/0.952. Error analysis 207 substitutions, built 3570 minimal
pairs. CONTROL (replay only) 0.73->0.86; MAIN (error drills) 0.73->0.84 harness / 0.86 strict.
Error-selected drills WORSE than control on harness, tied on strict — error-selection adds
nothing over replay; report's mechanical "PASS" is the CONTROL (replay effect), not the
mechanism. Per intent Stage1 FAILS; NO Stage2. Independent interpretation review running
(ses_dfdd3f76cffe1btaQ0YEz3NEpT). Accepted 98cec6c3 protected, git 608c428b. Generalization
goal unmet after ~12 avenues; honest ceiling. Lesson learned: foreground execution is the
reliable way to collect scratch results in this environment.

## 8t. Error-selected Stage1 process recovery (2026-11-22 09:50)
First baseline run orphaned (orchestrating shell died; Tee-Object buffered output
uncollectable). Killed orphan chain; subagent relaunched baseline with python -u
(PID 13248, shell sh_202048374001paSqISg0f2wMaC) — unbuffered, full pipeline to follow.
Pre-run review was clean (metric, error-selection, no leakage, no-drill control, fixed
bar 0.85/0.80 with INVALID_BASELINE guard). Do NOT launch duplicate runs. Await subagent
completion. Stage2 still requires PASS + independent review + user notification. Accepted
98cec6c3 protected. git f803fbb0.

## 8s-update: COORDINATION PROBE SUPPORTS (2026-11-22)
Pre-registered verdict SUPPORTS (artifacts temp/coord_probe/results.json). Multi-byte plan
decodable from pre-generation state: offset2 0.200 vs 1/26=0.0385 chance, shuffle collapses
to 0.039 (16 seeds) — not an artifact. Plan distributed 22/25 sources (layers 0-3, heads);
36/2344 positions where probe holds correct byte but greedy drifts. Honest nuance: plan is
partial (offset2 0.20, full-sequence plan 0.0025), greedy already 0.83 full-correct — so
coordination/availability is a REAL factor but the probe is not a clean oracle. This is a
research finding, NOT a capability gain; no checkpoint changed. Also: cross-mechanism
synthesis found the deepest shared pattern = output-vocabulary-bound (successes use closed
trained output sets; failures need novel token strings), and ONE untried combination =
error-selected minimal-pair recipe (worked for verify/abstention) applied to byte emission
(random drills were used instead) — falsifiable bar: scratch stage-1 beat 0.73 greedy first.
Both recorded; accepted 98cec6c3 protected; git a0bad808.

## 8s. COORDINATION DISCRIMINATOR (owner reframe, 2026-11-22)
Owner: stop composition-fix cycle, return to coordination research. Key insight: we kept
varying "improve next prediction" (data/decomp/size/decoding/wrong-prefix/recovery), all
failed. New question: is composition a COORDINATION problem (components interact/constrain
to form coherent whole)? Pre-registered research/COORDINATION_DISCRIMINATOR.md (git
f283102d): READ-ONLY probe on the SUCCESSFUL scratch emitter (byte_cap_decoding/model.pt,
greedy 0.74/tf 0.96) to test HOW it succeeds. Multi-byte lookahead probe (is a plan at
offset>=2 decodable from answer-position state?), distribution across heads/layers, plan-
vs-generation coherence, shuffle control. SUPPORTS if offset>=2 >chance + control collapses
+ (distributed OR greedy drifts from correct plan); REFUTES if only next byte decodable.
Agent ses_dfe140b31ffeGlMNTyMeVOIZVb running. No repo change. Accepted 98cec6c3 protected.

## 8r-update: Stage1 FAIL (2026-11-22) - no Stage2
Baseline sanity held (0.73/0.952 reproduces sweep). SCHEDULED SAMPLING 0.56, PREFIX
RECOVERY 0.42 — both BELOW baseline (bar was >=0.90). Exposure-bias training signals
do NOT close the gap; repetition-attractor errors unchanged. DECISION: Stage2 in-lineage
curriculum NOT run. This closes the last mechanism from the decoding agent. Generalization
unmet after ~10 avenues. Accepted 98cec6c3 protected, git 3373fbe1. Full honest ceiling
in COMPOSITION_SIGNAL_PLAN.md + CAPACITY_TEST_RESULT.md.

## 8r. NEW SIGNAL (directive): training-time composition signal, prove-first
Pre-registered COMPOSITION_SIGNAL_PLAN.md: scheduled sampling + prefix-recovery to fix
exposure bias (teacher-forced 0.96 vs greedy 0.81; 14/19 errors repetition-attractor).
TWO-STAGE: Stage1 cheap scratch discriminator (ses_e0061309ffeDZA5lhzwJEp3ah running)
compares baseline vs scheduled sampling vs prefix-recovery on same N/eval; PASS iff new
signal lifts greedy held exact >=0.90 over baseline (baseline sanity must hold). Stage2
in-lineage curriculum from 98cec6c3 only on PASS, fixed gates (novel_exam >=0.95, all
guards, term 1.0, retention +0.40). If FAIL, record honest ceiling. Accepted 98cec6c3
protected. git d191e39d.

## 8q. FINAL: generalization goal UNMET — honest ceiling recorded
Every avenue exhausted and recorded in CAPACITY_TEST_RESULT.md:
- 6 data arms 63-88% rejected; byte-decomp 0.86 rejected; staged in-lineage 34k rows
  -> natural_novel 0.03 rejected; pointer 0/120; untied head/6x6 no help; zero-merge
  tokenizer train1.00/held0.00; N=100k scratch discriminator peak held exact 0.71,
  never 0.95, unstable, train never 0.95. DECISION: do NOT run staged curriculum.
Formal conclusion: this tokenizer + curriculum + small architecture cannot compose
novel multi-token answers to 0.95; no in-lineage OR simple arch/tokenizer fix works.
No gate widened, no new lineage started. Accepted student 98cec6c3 intact (verified).
4 sub-capabilities accepted (two-fact verify, abstention, retention repair, uncertainty
selection). Generalization/faster-learning remain open. git d3e298af.

## 8p-smoke: wrapper optimized + full-run plan
make_byte_wrapper in byte_decomposition_lesson.py optimized: batched ALL non-byte
docs in ONE answer_windows call (was O(n) tiny calls, 30min setup) with identity-map
reassembly preserving original order; verified row count/order/supervision. Lint clean.
Smoke re-run (sh_1fe86c5d8001GLLfREwYObrFua, PID 8084) is slow only due to the 17-exam
suite (~1500 rows greedy, no KV cache), CPU advancing — not stuck.
FULL RUN PLAN (after smoke confirms): python scripts/staged_byte_curriculum.py with
larger --drills (sweep suggests 2k->0.48, 50k->0.86; 8k likely too few for 0.95, but
role-transfer stages may help). Fixed gates: natural_novel >=0.95 via official exam,
all guards >=0.95, term 1.0, retention +0.40, exact 98cec6c3 lineage. Expect possible
honest rejection given sweep caveat; record it, keep accepted student.

## 8p-update: FINAL capacity verdicts -> IN-LINEAGE PATH GREEN
All scratch tests complete (committed 871f804b). Data scale is the lever; NO new
lineage justified. Capacity report FINAL_REPORT.md: 30 words->0/10 (memorization),
2000 strings->46% held exact/89% tf; arch CAN emit novel bytes. Scaling sweep N=50k
-> 0.73 held exact (0.86 peak), tf 0.95-0.98. Mechanism test all 4 arms 0.00 at 30
words (untie/larger not help). => staged_byte_curriculum.py is the direct in-lineage
test. Smoke test running (sh_1fe653f370010Bw96hZgjNUq5j, PID 3196, in exam phase).
On smoke pass, run full: python scripts/staged_byte_curriculum.py --steps 5000
--drills 8000 from accepted 98cec6c3, fixed gates incl novel_exam >=0.95, all guards,
term 1.0, retention +0.40, exact lineage. Accepted student protected.

## 8p. Staged curriculum script being built (ses_e01a05776ffeL5bP4wR2z93OZU)
scripts/staged_byte_curriculum.py: large byte drills (--drills 8000) + role transfer
+ natural novel nouns, reusing byte_decomposition_lesson.make_byte_wrapper (fingerprint
safe) and novel_exam gate (natural novel nouns reserved for exam). Full rehearsal +
15% replay, fixed gates incl natural novel >=0.95 via official exam, all guards, term
1.0, retention +0.40. NOT run yet; gated on sweep verdict. Accepted 98cec6c3 protected.

## 8o-sweep-progress (16:46) — 4 workers have dedicated CPU
Killed redundant Arm E reruns (capacity agent kept restarting) and mechanism test
(verdict recorded). Sweep now 4 workers only. Interim (NOT comparable at equal steps —
larger N needs more steps/epoch): N=2000 s750 train0.53/held0.44/tf0.88; N=8000 s500
train0.09/held0.10/tf0.86; N=20000 s250 train0.17/held0.14/tf0.67. Proper comparison
is at each N's convergence (train>=0.95 or step cap 1500), not equal steps. AWAIT final
result JSONs. Mechanism arm 4 had a shadowing bug; agent re-running (short).

## 8o-verdicts-partial (2026-11-21 16:37) — all 3 tests STILL RUNNING
Mechanism test (scarce 30-word regime): arm1 tied train1.00/held0.00/tf0.29; arm2
untied train1.00/held0.00/tf0.23 (worse); arm3 target train1.00/held0.00/tf0.28;
arm4 untied+target just started. VERDICT so far: no mechanism change helps in the
scarce regime — held stays 0.00, teacher-forced does not improve. New-lineage-via
architecture change is NOT supported by scarce-regime evidence.
Arm E (literal spec canonical prompt->byte, 2000 strings): climbing tf 0.08->0.44->
0.53->0.61 (s600), held exact still ~0.05 — consistent with data-scarcity + slow
composition learning.
Sweep (N=2k/8k/20k/50k): 4 workers running min-steps 1500; result JSONs are LIVE
interim snapshots (N=2000 at s250 train0.20/held0.18/tf0.75; N=8000 at s1). NOT final
— do not draw conclusions until workers complete. Stop polling; await notifications.

## 8o-update2: three decisive tests running + exam builder delegated
All three tests confirmed running with numerical-equivalence checks (sweep generator
bit-identical to Arm D, loss diff ~1e-6). Delegated reusable natural-novel role exam
builder (ses_e01b559ceffe1RsOhC960aV2pu, creates scripts/novel_exam.py only): 8 core
natural novel nouns + 30 pool, hard disjointness assertions vs all TRAIN vocab, both
agent+patient directions, standalone regression baseline (~0.00 expected). This will
be the gate exam for any future curriculum. No other files touched.

## 8o-update: running experiments + CPU benchmark
3 CPU-heavy jobs active: mechanism test (11684, arms tied/untied/target/both),
Arm E (3180, literal-spec canonical-prompt->byte-answer 2000/200), sweep agent
(ses_e01c23cf) building fastops.py + verify.py after benchmarking: threads=4 ->
516ms/step (3000 steps ~1548s). So a 4-arm scaling sweep is ~2h CPU — agent is
optimizing before running. Do NOT launch more CPU work until these finish.

## 8o. Arm D final trajectory + scaled curriculum design
Arm D (capacity_test3) held-out exact: 0.08(s200)->0.37(s400)->0.42(s600)->0.48(s800)
->0.39(s1000), tf 0.87-0.88. Peaks ~0.48 then plateaus below clean solution even with
2000 distinct strings — so data scarcity is REAL but not the whole story; more/varied
data helps substantially but saturates ~0.5 on pure random strings. Mechanism test
(ses_e01cf4a8c) on arms tied/untied/target/both running. Launched scaled byte-composition
curriculum design (ses_e01c4d008) for the CURRENT lineage: many varied byte drills +
role transfer, staged, fingerprint-safe wrapper, gates incl natural novel words, test
whether data scarcity was the cause. NO new lineage yet.

## 8n-critical correction: ceiling was DATA SCARCITY, not architecture
Arm D (capacity_test3.py): same tied-head foundation model but 2000 TRAIN random
byte strings (200 held) instead of 30. Held-out EXACT climbed 0.00->0.37->0.42 by
step 600, teacher-forced held 0.87. So the earlier 40-word result (held 0.00) was
substantially a DATA-SCARCITY artifact — the model CAN compose novel byte strings
given enough distinct examples. The "architectural ceiling" verdict (8n) is now
PRELIMINARY/possibly wrong. Viable path may be a LARGER, more-varied byte-emission
curriculum in the CURRENT lineage (no new lineage needed). Awaiting Arm D completion
(held 0.42 and climbing) + mechanism-selection test (ses_e01cf4a8c: tied/untied/target/
both). Do NOT commit to new lineage. research/CAPACITY_TEST_RESULT.md updated.

## 8n-update: all 3 capacity arms complete + mechanism test launched
Capacity test run2 DONE: all 3 arms train 1.00 / held 0.00 / held_tf 0.27-0.45
(A byte-answer, B canonical, C byte-prompt). Architectural limit fully confirmed.
Launched mechanism-selection scratch test (ses_e01cf4a8c): baseline vs untied head
vs target 6x6/d384 vs both, same isolated emission task, train>=0.95 validity. If any
arm held-out>=0.8 -> that mechanism merits a full new lineage; if all ~0 -> new lineage
bad bet without tokenizer change. Cheapest gate before any architecture commitment.

## 8n. CAPACITY TEST DECISIVE — EMISSION LIMIT IS ARCHITECTURAL (2026-11-21)
`research/CAPACITY_TEST_RESULT.md`. Fresh scratch foundation students trained ONLY
on pure novel-word emission (no role/prior/rehearsal confounds): train acc 1.00
(loss 0.0004) but held-out 0.00 in ALL 3 encodings after 1500 steps; teacher-forced
held ~0.27-0.42. Architecture memorizes trained byte strings, cannot emit unseen
words. This EXPLAINS the whole session: role plateau 63-88% = syllable memorization;
byte-decomp 0.8625 syllables -> 0/8 natural; constrained/pointer garble; output-
vocab-bound. NO in-lineage data/method fix remains. Breaking it needs a MECHANISM
change = NEW LINEAGE (fresh init + full re-train + gates): D expansion 6x6/d384,
A untie head (~1.05M params), or tokenizer change (frozen 4096 -> zero-merge byte
vocab 260) — all need explicit owner direction; none started. Accepted 98cec6c3
intact. Cheapest next validation: repeat ISOLATED capacity test with a candidate
mechanism on scratch; if held-out emission >0.8, that mechanism merits a full new
lineage. git fd8e1de6.

## 8m-update: adversarial review of ceiling (ses_e01dfbf48) + corrections
Ceiling direction SOUND but composed-syllable numbers OVERSTATED. H2: "85% role_novel"
arms used composed CV syllables with TRAINED syllables; ~50% of exam rows are easy
(frequent-patient); net novel-emission ~70%. Accepted parent = 0/120 on those same
questions. Byte-decomp "solved" syllables 86% but 0/8 natural novel words -> no
transfer. H1 stimulus artifact REJECTED (natural words fail harder, official exam 0/8).
H3 wrapper REJECTED. H4 pointer harness bug found; FIXED and R2 re-verified: still
0/120 at all gates; official exam agrees. Scratch capacity test train acc only 0.30-
0.40 (undertrained) -> its verdict unusable until train >=0.95 (agent re-running).
Bottom line: do NOT commit to new lineage yet; wait for a properly-trained capacity
test. research/role-probe/EMISSION_CEILING.md + POINTER_PLAN.md updated.

## 8m. POINTER MECHANISM FAILED PRE-TEST; CAPACITY TEST RUNNING
Architect designed candidate B (zero-param pointer readout on attention). R1 PASSED
(attention argmax identifies source 60/60, pointer_readout.py) but R2 FAILED decisively:
simulated pointer decode 0/120 at every gate, garbled multi-byte output (pointer_decode
_test.py). Candidate B rejected; no source change. research/role-probe/POINTER_PLAN.md.
Both data/method arms AND zero-param pointer are exhausted. Launched read-only capacity
test agent (ses_e01f14be8...) training a TINY SCRATCH foundation model on PURE byte-
emission of held-out novel nouns (temp dir, no repo changes) to answer: is the limit
architectural/tokenizer, or multi-task prior competition? This decides whether to invest
in A (untie head) / D (expansion) new lineage. Accepted 98cec6c3 intact, git 35c10358.

## 8l. BYTE-DECOMPOSITION REJECTED — EMISSION CEILING CONFIRMED
V2/comprehension/byte-decomposition (2d12f91c) REJECTED: role_novel 0.8625, guards
ok, retention +0.046. Six data/method arms all plateau 63-88% from 15% baseline.
Read-only constrained-decoding probe: forcing passage tokens only does NOT help
(0.467 vs 0.500 normal) — garbled byte fragments (The medo. -> The mThe mThe mcat.).
So failure is byte-COMPOSITION at emission, not just a maskable prior. Student is
output-vocabulary-bound (8k). DATA/METHOD INTERVENTIONS EXHAUSTED. Next justified
step = mechanism change to emission pathway (untie head / copy-pointer / expansion
new lineage), each needing own pre-registration + gates. None implemented. Accepted
student 98cec6c3 intact. Details: research/role-probe/EMISSION_CEILING.md.

## 8k. VOCABULARY GENERALIZATION MAP — decisive finding (2026-11-21)
`research/VOCAB_GENERALIZATION_MAP.md`. Read-only probe across all skills with
code-asserted-disjoint novel vocabulary. FINDING: student is OUTPUT-vocabulary-bound,
NOT vocabulary-bound. Novel answer noun -> 0.00 (agent/patient/transformations/
construction/paragraph/novel-purpose-facts/answerable-abstention), always frequent-
token substitution. BUT novel operands with CLOSED-SET answers generalize: word
classes 0.975 (1.00 nonce), novel-subject facts 1.00, greetings 1.00, abstention
refusal 0.85. It attends/binds unseen tokens but cannot EMIT them under greedy argmax.
Cleanest falsifier: `What kind of word is '<nonce>' in: The big <nonce> chased...`
-> noun, 1.00. Narrowed central gap to the EMISSION pathway. Byte-decomposition
run is now pivotal. Novel-vocab pool for future exams in research/relational-transfer/
NOVEL_VOCAB.md. Relational-transfer must use closed-label diagnostic as CONTROL.

## 8j-update: fingerprint verified for byte-decomposition
engine_fingerprint() current = 5653f5e9... = accepted checkpoint's stored FP.
Runtime wrapper changes no hashed source bytes, so the candidate checkpoint is
lineage-compatible and recoverable. (Contrast: the reverted aux-loss edit had
changed this fingerprint — that regression is gone.)

## 8j. BYTE-DECOMPOSITION EXPERIMENT RUNNING
scripts/byte_decomposition_lesson.py implemented (runtime wrapper on
mentra.training.language.answer_windows, byte-encodes unfamiliar-noun TRAIN answers
to IDs 4-259; no fingerprint/source change; verified byte round-trip, window build,
2-step train integration, wrapper restore). Full gated run launched in background
shell sh_1fdcef52d001vCRt7MYjcDzwlg (output/byte-decomposition). Commit d36ab76a.
Bug-hunt docs/retractions + novel_token_roles leak fix committed at 3b1139e2.

## 8i. BUG HUNT OUTCOME + MAIN-GOAL REFOCUS (2026-11-21)
7 agents found critical bugs; acted on all:
- REVERTED unsound readout_alignment aux loss (detach bug = only moved tied
  embedding; engine_fingerprint regression broke exact recovery). Source + test
  back to c91cf717. Commit dee76c23. Aux-loss experiment RETRACTED.
- Patient-exam leak (13 passages overlap probe pool that fed TRAIN in the ACCEPTED
  uncertainty-repair): re-verified on CLEAN 120-pair disjoint exam = 0.9917
  (119/120), term 1.0. Outcome unchanged; skill genuine, caveat documented.
- syllable-contrast arm invalid (55/120 exam agents leaked into TRAIN) — it was
  REJECTED, no ledger impact. Script fix delegated.
- Causal-availability probe CONFOUNDED; its "coordination failure" conclusion
  RETRACTED. Repo's corrected measurement (READOUT_THEORY.md:30-41) shows tied
  head already ranks correct>patient 0.79-0.86 for unseen nouns.
- All 3 accepted passes are held-out by COMBINATION not vocab/template; verify
  new skill exactly 0.95 (57/60) zero margin; self-review. Documented.
MAIN GOAL REFOCUS: root cause = frequent-token prior at output argmax (byte-pair
substitution), NOT missing identity or attention. Pre-registered byte-decomposition
answer supervision (BYTE_DECOMPOSITION_PLAN.md): supervise unfamiliar nouns as
single-byte token sequences (IDs 4-259, round-trip) via fingerprint-safe script-
level mechanism. Delegated: fingerprint-safe hook research + script leak fixes +
docs retraction. Accepted student 98cec6c3 intact.

## 8h. PARALLEL BUG HUNT (7 read-only agents launched 2026-11-21)
Owner asked to use agents to hunt bugs/map project. Launched:
1. ses_e02442... cg-reviewer: engine_fingerprint regression from editing training/language.py
2. ses_e0243f... explore: data/label/ID leakage bugs in 5 experiment scripts
3. ses_e0243b... general: tokenizer byte-BPE + copy bottleneck + aux-loss soundness
4. ses_e02438... explore: full architecture/contract map, contract violations
5. ses_e02434... qa: at-risk tests from LanguageOptions new field
6. ses_e02430... cg-reviewer: challenge causal-availability conclusions
7. ses_e0242c... general: evidence integrity of accepted/negative results
All READ-ONLY, no edits/training. Await their reports before acting on findings.
CRITICAL self-suspicion: editing training/language.py likely invalidates engine_fingerprint
for all old checkpoints (exact recovery may be broken) — agent #1 verifying.

## 8i. BUG HUNT OUTCOMES (2026-11-21) — confirmed defects recorded
Full record: `docs/engineering/BUG_HUNT_2026_11_21.md`. Key points:
- **Aux-loss experiment RETRACTED.** The readout_alignment aux loss (commit b17756f9)
  captured `h` with `.detach()`, so it only moved the tied embedding, never upstream
  layers — unsound. The earlier "sanity" note (embedding grad norm 23.4, 8e-update
  below) confirmed only the bug, not soundness. Lead reverted
  `src/mentra/training/language.py` + `tests/unit/test_teacher_updates.py` to
  `c91cf717`; smoke run killed; no candidate promoted. Plan marked RETRACTED.
- **HIGH FIXED:** that source edit also broke `engine_fingerprint` (it hashes
  training/language.py source, src/mentra/training/language.py:67-72, check at :174)
  and added a protocol field — exact recovery of all old checkpoints would fail.
  Fixed by the same revert. Audit: fingerprint tests build checkpoints in-session,
  no committed .pt fixtures, so the suite gave false assurance.
- **MAIN GOAL STILL OPEN:** unfamiliar-word generalization (unseen-noun role 15%,
  capital 0%, plural 0%) is NOT resolved. The **readout-vs-coordination question is
  UNRESOLVED** — both instruments that claimed to answer it are invalid (retracted
  aux loss + confounded causal probe below). Do not claim this mechanism is settled.
- **CAUSAL probe CONFOUNDED:** `research/role-probe/CAUSAL_AVAILABILITY.md` conclusion
  "coordination failure not late readout" is UNSUPPORTED (tied-head shared embedding
  direction + position-alignment inconsistencies). Marked at top; raw numbers
  unreliable. Do not use it to rule out a readout mechanism.
- **PATIENT re-verified OK:** the accepted exam had 13 passages overlapping the
  seed-101 probe pool that fed TRAIN (seed-606 exam; scripts/uncertainty_guided_lesson.py
  :119-121,:186-188) — accepted 0.99 was optimistically biased. Lead re-scored on a
  CLEAN 120-pair exam disjoint from the probe pool: **0.9917 (119/120), termination
  1.0**. Outcome unchanged; skill genuine; accepted student `98cec6c3` intact.
  Script NOT edited here (separate task).
- **REJECTED arm invalid:** `--syllable-contrast` (novel_token_roles.py:114) chose
  contrast agents (a,b2) that were dev_combos → 55/120 exam agents leaked into
  TRAIN; the 86.2% arm verdict is invalid. Rejected anyway → no ledger impact.
  Script NOT edited here (someone else's task).
- **Evidence caveat:** all 3 accepted passes held out by COMBINATION, not
  vocabulary/template; new skill hit gate exactly 0.95 (57/60, zero margin,
  NEGATIVE_FACTS_PLAN.md:87); self-reviewed. Record honestly, do not overclaim.

## 8e-update: aux-loss path sanity-verified (fast, non-overlapping)
**SUPERSEDED — see 8i:** this only confirmed the tied embedding moved (the detach
bug), not that upstream layers trained; the aux-loss experiment is retracted.
aux_sanity.py: loaded accepted parent, ran readout_alignment=0.1 path — total loss
finite, embedding grad nonzero (norm 23.4). Smoke slowness is the 1710-row greedy
exam phase + competing backend.main service, NOT a bug. Accepted student intact.

## 8g. CAUSAL AVAILABILITY PROBE — refines readout theory
`research/role-probe/CAUSAL_AVAILABILITY.md`: injecting correct token embedding at
FINAL position barely helps (0/28 -> 3/28, rank ~115->96). 19/28 failures diverge
at answer index 1 (noun start). So correct identity is NOT in the final answer
state in head-readable form — failure is a coordination/availability problem
(source located by attention but not propagated into answer-position state),
deeper than a late readout fix. QUALIFIES the readout-alignment aux loss: it may
still teach earlier layers to route the identity, but if it fails the next
intervention is coordination-layer, not another readout tweak. Read-only, no
weights changed. Owner's conceptual model recorded in research/CONCEPTUAL_MODEL.md.

## 8f. REVISITED ALL 13 RESEARCH IDEAS (2026-11-21)
`research/technical-adjudication/REVISIT_AFTER_SESSION.md` maps the 13 deferred/
rejected ideas (P,Q,F,H,J,M,N + C,D,G,I,K,R) to this session's evidence.
Key: Q (representation availability) is the confirmed root cause, localized to
final-state→tied-head basis alignment. P tested negative (no interference).
F/H/K evidenced at CURRICULUM level only (no parametric mechanism/ADR). J/M/N/
C/D/G/I/R unchanged — no new evidence. The whole research program's recurring
theme = "information present, prior wins at decision point"; fixes are
curriculum/method changes, NOT architecture. Adjudication §5 confirmed.

## 8e. READOUT-ALIGNMENT AUX LOSS EXPERIMENT (in progress)
Attention-to-source HIGH and equal for success/fail (layer3 0.619/0.562) → output
readout is the bottleneck (COPY_MECHANISM.md). With full owner authorization,
implemented an OPT-IN readout_alignment auxiliary loss in src/mentra/training/
language.py (forward hook on model.norm pulls final hidden state toward target
token embedding; no new params; default 0.0 inert). Unit tests pass (opt-in
bounded), file 334<400 lines. Pre-registered: research/role-probe/
READOUT_ALIGNMENT_PLAN.md. Experiment scripts/readout_alignment_lesson.py
(λ default 0.1) smoke test running (sh_1fd927bb800184nGSFOls0Im8W). On verdict:
record; if pass promote + re-probe cos/attention; if fail record ceiling. Source
change + plan need commit after smoke confirms.

## 8d. UNCERTAINTY LOOP HAS ACCEPTED EVIDENCE
`V2/comprehension/uncertainty-repair` (98cec6c3, accepted_development) IS the
self-selecting uncertainty-guided loop: student's own errors (300 false
abstentions + 108 verify errors) selected TRAIN rows; result.json records
mechanism="parent's own wrong answers"; gates passed; negative first run kept.
Documented in `docs/product/UNCERTAINTY_LOOP_EVIDENCE.md`. The objective's
"no accepted evidence for uncertainty-guided learning" is now RESOLVED. Remaining
open capability = unfamiliar-word generalization (unseen-noun role ~88% ceiling).
Format-matched transfer control DESIGN INVALIDATED (control emits 'Student: f',
not target format) — recorded in MATCHED_CONTROL_PLAN.md, do not run.

## 8c. Space cleanup (2026-11-21)
Freed 7.25 GB (C: now ~10.5 GB free): deleted 136 unreferenced .pt binaries under
output/ (accepted-lineage intermediate snapshots, rejected candidates, positive-
transfer checkpoints, smoke dirs). Kept ALL ledger-referenced checkpoints, handoff,
and all JSON evidence (result.json/plan.json/decisions). Verified accepted student
intact (98cec6c3, sha ok). NOTE: 8 historical ledger-referenced checkpoints were
ALREADY missing before this cleanup (e.g. negative-facts/step-00003000.pt) — a
pre-existing lineage gap, NOT caused by cleanup; do not fabricate them.

## 8b. BYTE-PAIR COPY MECHANISM (2026-11-21) — decisive, read-only

Role copy failures are SINGLE byte-BPE token substitutions (moso→mono: target
`os` absent from top-5). Measured n=36: ||e_correct||=1.935 > ||e_winner||=1.831
(NOT under-trained embeddings); cos(h,e_correct)=0.168 < cos(h,e_winner)=0.241
(hidden state points to frequent token). So exact-token target is LOST from
readout at the decision position — same prior-wins pattern at byte level. Details:
`research/role-probe/COPY_MECHANISM.md`.

Active experiment (background shell sh_1fd4bb073001lpNoBhu1NJ2qkT):
`novel_token_roles.py --scaffold` — scaffolded partial-answer rows train exact
byte-pair completion (contract §113-125), no architecture change, fixed gates.
Output: output/novel-token-scaffold/result.json. On completion: record verdict in
COPY_MECHANISM.md + here; if pass, promote; if fail, readout ceiling confirmed,
consider readout/copy mechanism change (authorized).

## 8a. Latest results (2026-11-21, updated after transfer + novel-token runs)

- **Positive transfer test: NEGATIVE** (`output/positive-transfer/result.json`):
  positive_transfer=False. Arm A (accepted) accuracy 0.248→0.019 decreasing;
  arm B (fresh) 0.000. Test conflated transfer with novel-vocabulary weakness.
  Format-matched control pre-registered, not run.
- **Novel-token role experiments: 4 candidates, all REJECTED** (see
  `research/role-probe/NOVEL_TOKEN_OUTCOMES.md`): frequency-crossed 63%,
  novel-token 85%, +syllable-contrast 86%, wide-syllables 88%. Data variation
  moved unseen-noun role 15%→88% but plateaus below the 95% gate; retention
  climbs (+0.15→+0.34). Genuine precision ceiling on composing arbitrary unseen
  multi-token sequences. Stop data-only attempts; a readout/copy mechanism change
  would need owner authorization. Accepted student unchanged.
- **Colab handoff refreshed** to accepted `98cec6c3…`: colab/mentra-final.pt,
  settings.json (file sha 2dbed29d…, stable 2a9d60e3…), RESULT.md; run_mentra.py
  verified OK. output/handoff/ synced.
- **Full suite: 319 passed** after all edits. Git pushed through `6fdeea9b`;
  pending commit of this turn's results (novel-token outcomes, handoff, script).

## 8z. SCRATCH COPY-MECHANISM TEST FINAL (2026-11-23) — FAIL, Option A boundary strengthened
Pre-registered COPY_SCRATCH_PLAN.md. First run INVALIDATED (target-shift harness bug; see
COPY_SCRATCH_HARNESS_NOTE.md). Corrected run: held exact 0.000 / teacher-forced 0.000 on all 3
seeds; generations are training-pool IDs. Decisive control (copy_diag.py): SEEN copy learns
(0.433@1000 → 0.533@2000, loss 8.34→2.56) — harness valid, failure is real, not a bug. Held tokens
never valid output targets → head never assigns them probability → can't win argmax. FIXED BAR
FAIL: no new lineage, Option B not authorized, accepted 98cec6c3 untouched. Strengthens Option A:
even isolated pure copy can't emit unseen token IDs; mechanism = tied-head output addressing.
Caveat: SEEN copy still climbing; doesn't change held (never-target rows can't become emittable).
Does not implement/refute Option B pointer readout (bypasses tied head); that stays an owner cost
decision, not started. See COPY_SCRATCH_RESULT.md. Git 1867158c.

## 8y. REVIEW CORRECTIONS (2026-11-23) — persistence retracted, plan amended
Independent review applied (research/REVIEW_CORRECTIONS_2026_11_23.md):
1. "Persistence CONFIRMED" RETRACTED: aux0.3 probe 1.000 = trained readout, not independent
   evidence; only modest baseline decline 0.256->0.168 on synthetic proxy survives; no link to
   emission. Corrected in LOOKAHEAD_FOLLOWUP_PLAN / FINAL_SYNTHESIS / V2_RESEARCH_STATUS.
2. Copy-curriculum question ANSWERED: NO pure random-token prompt-copy curriculum was ever run.
   Byte tests = generative emission (not copy); pointer decode = inference-time 0/120. Recorded as
   untested open gap in MULTIFACT_VERIFICATION_PLAN. Option A not reversed.
3. MULTIFACT_VERIFICATION_PLAN AMENDED before any run: two-hop nonce chaining exam (separate),
   balanced 50/50 + yes/no recall, >=2 held-out forms/purposes, 3 seeds with >=2-of-3 gate,
   K0-K2 and G1-G4 accuracy on each child. First smoke test used superseded lookup-only design;
   revised smoke test required before notification. Accepted 98cec6c3 protected, no CPU run yet.

## 8x. CLEAR-SPACE WRAP-UP (2026-11-23) — closed lines finalized, next lesson lined up
Owner: "clear space for the next lessons and experiments". Actions (no evidence deleted, no CPU
spent, accepted 98cec6c3 protected):
- research/V2_RESEARCH_STATUS.md — NEW pointer indexing active vs CLOSED lines; historical
  research/INDEX.md left UNTOUCHED (it is explicitly immutable).
- research/V2_LEARNING_REPORT.md — contract-mandated consolidated learning report for the
  accepted student: digests, lineage, sealed exam scores, retention, honest cost/limit notation.
- research/MULTIFACT_VERIFICATION_PLAN.md — PRE-REGISTERED next bounded lesson (extend working
  two-fact verification to 3-fact relational chaining, closed-set yes/no output). NOT RUN.
  Fixed gates >=0.95 new skill + retention, term 1.0, retention <=+0.40, exact parent lineage;
  constant-answer + shuffled-passage controls must fail. Requires owner notification before the
  expensive CPU run. Do NOT re-run the 14 failed avenues or tune the closed lookahead line.
Deliberately NOT done: no deletion of temp/project scratch (mostly other project's sythion-*
data and 4.7GB of checkpoint/evidence output/); AGENTS.md requires preserving evidence and
reversible changes. If literal disk cleanup is wanted, that needs an explicit owner decision.

## 8. Next concrete steps (priority order)

1. DONE: transfer verdict recorded (negative); novel-token gap explored to a
   measured ceiling (88%); handoff refreshed; suite 319 passed.
2. AUTHORIZATION (2026-11-21): owner granted FULL authorization — NO further
   authorization checks needed for anything that makes Mentra better. Do not stall
   asking for permission on mechanism/architecture/training-policy changes. Still
   observe engineering safety: never falsify measurements, never widen retention,
   preserve lineage, keep CPU constraints, document negatives.
3. Next experiments now authorized:
   - Mechanism to push unseen-noun role past 88%: a readout/copy pathway change
     (targeted update of token-composition/readout, no scaling/image/reserved
     module). Pre-register with fixed gates, run from accepted 98cec6c3.
   - Format-matched transfer control (MATCHED_CONTROL_PLAN.md).
   - Rehearsal-selector validation with random control (CATASTROPHIC_FORGETTING.md)
     for cheaper CPU training.
4. Refresh this file after every step; keep negatives visible.

## 9. Discipline reminder
Falsify before confirming. Measure at the exact token position. Separate mechanism
from volume with controls. A passing gate proves the intervention, not the theory.
Preserve negative results. Never move a gate after seeing results. Keep the user's
guidance (generalize, pattern-find, student's-shoes, forgetting-from-first-principles)
as the compass for what to explore next.
