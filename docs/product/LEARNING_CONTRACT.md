# Mentra Academy — authoritative learning contract

**Owner architecture lock — 2026-12-22: one student, one curriculum, one training system.**

Mentra must not develop parallel Academy and reasoning students or maintain a second trainer as a fallback. The canonical production student is LanguageConfig.student() (4,458,752 parameters, frozen 4,096-token byte-BPE, 8,192-token context). The foundation configuration is only the existing lineage's 512-token pre-extension state; the approved extension changes context capacity without changing parameter shapes or initial weights.

All curriculum stages use the same native document schema, tokenizer, Transformer, shared training.language engine, continuation mechanism and acceptance ledger. The permanent stage order is letters → sentences → stories → paragraphs → reasoning → metacognition. Reasoning uses the six-phase, phase-balanced objective inside the shared trainer. QUEST/metacognition follows reasoning; it is not merged into Dataset 01.

Continue begins the next lesson from the accepted checkpoint and uses the fixed 15% prior-lesson rehearsal policy. Recover resumes the exact interrupted run with its optimizer and RNG state; it is not an alternative teaching method. Review-candidate is the only route that can move the accepted pointer after the normal development/retention checks and independently hash-bound transfer/retention qualification. A rejected candidate stays rejected; the accepted student remains the single authoritative parent. Never create a fresh production root or replacement student because a lesson fails.

A different lesson may have a different data adapter or mathematically specified objective option, but those differences must run through the shared engine. Disposable smoke tests and historical research scripts are not production workflows. No 300M-parameter replacement, tokenizer refit or new student lineage is part of this architecture lock.


**Reasoning alignment (2026-12-25, canonical specification v3.0 / operational template v2.5):** Dataset 01
proceeds from a reviewed baseline through a bounded scaffold and full reasoning
lesson on the same accepted student, with optional DEVELOPMENT-driven targeted
lessons. The normal ledger requires independent transfer, prior-skill retention,
and distinct reviewed format/phase outcomes, including independent review of
semantic handoffs. New records use marker-free v2.5; historical source records
and checkpoints remain unchanged. Sealed TEST is reserved for
the frozen final candidate and original baseline; it never selects weights or
provides corrections. KNOW corpus work and DPO/RL are deferred. Dataset 02
metacognition follows validated reasoning. See the canonical reasoning reference
and Dataset 01 README for the preregistration contract.


**Current owner decision — 2026-11-15:** V2 is the only active development track. V1 and its F-series qualification/G00–G08 delivery program are archived reference, not prerequisites or routine-work gates. Keep their code, tests, accepted checkpoints and evidence unchanged; do not extend them. The current [agent policy](../../AGENTS.md) permits direct commits to working branches and verified fast-forward integration; PRs are only for owner-requested review, with no independent reviewer required for routine work. Conflicting instructions below are historical. V2 checkpoint integrity, held-out separation and measured learning/retention requirements remain in force.


**Owner clarification, 2026-11-17:** Mentra is deliberately NOT trained like a frontier model on a large undifferentiated corpus. Learning must come from the authored curriculum, one verified lesson at a time, on the continuing student. Broad self-supervised pretraining on large external text is not part of this approach and must not be substituted for a curriculum lesson or presented as evidence of learning.

**Owner decision, 2026-11-23 — Option A (scope refinement) adopted.** After ~14 distinct, evidence-tested avenues, no promoted checkpoint emits unfamiliar answer-token strings under the 4-layer tied-head student's greedy argmax; at the time of this historical 2026-11-23 decision the accepted student was `V2/comprehension/uncertainty-repair` (`98cec6c3…`). **Current accepted identity is not fixed by this historical phrase**; it is read from `output/academy/ledger/accepted.json` and verified with `src/mentra/curriculum/planner.py accepted()`. Currently accepted on `main`: `output/character-cvc-assembly-v1/seed-42/step-00000720.pt`, `weights_sha256=cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4`, `checkpoint_sha256=3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248`, status `accepted_development`, scope development continuation only; not V1/F2/K0 or sentence mastery; no promotion. See [`docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md`](../operations/CURRENT_ACCEPTED_CHECKPOINT.md). The owner has chosen the honest scope refinement recorded in [`research/FINAL_SYNTHESIS.md`](../../research/FINAL_SYNTHESIS.md): the project's demonstrated reusable-representation result is **closed-set generalization** on the accepted skills (word classes on nonce words, novel-subject fact lookup, fixed phrases, two-fact verification, abstention). Emitting an arbitrary unseen multi-token answer string is a **measured architectural boundary** of the current tied-head emission layer, not an unmet near-term gate or a reason to widen any gate. This decision does NOT change the mission, loosen the 95%/retention/lineage integrity requirements, start a new lineage, or claim novel-token emission as achieved. The alternative — Option B, a new-lineage copy/pointer output-addressing mechanism — is a costed future direction presented in the synthesis but **not authorized or started**. Do not re-run the 14 failed avenues or pursue post-hoc λ/steps/data tuning of the closed lookahead line. Future work on emission generalization requires a genuinely different mechanism and explicit owner direction.

### Resolution note (2026-11-15 decision) — read before the historical sections below

The 2026-11-15 decision at the top of this file governs which track is active:
**V2 is the only active development track.** Everything below that sets out the
F0–F4 / K0–K2 "official Academy progression" or the G00–G08 delivery gates is the
**archived V1 program (2026-11-12)**, preserved as historical reference and as
the statement of the learning-integrity method — not as an active gate sequence.

- V1 F-series status (for example "F1 accepted, F2 not qualified") and G00–G08
  gate status are **historical records**. They do not block, gate or sequence V2
  dataset or lesson work.
- The *method* those stages express — one continuing student, bounded lessons,
  held-out examinations, prior-skill retention, immutable checkpoint lineage and
  honest cost reporting — **remains in force for V2** (restated in
  [`AGENTS.md`](../../AGENTS.md)).
- Where body text below says a V1 stage or gate is "binding," a "mission lock,"
  "not passed," "not qualified" or "required before K0," read that as the
  historical V1 program status, not a current blocker for V2.
- No research verdict, evidence hash or failed/inconclusive result has been
  changed; only the active/archived framing is clarified here.

**Owner decision, 2026-11-12 (V1 — archived for track selection by the
2026-11-15 decision above). Status: binding product/training requirements for the
V1 program, NOT evidence of an implemented learner. Its learning-integrity
method remains in force for V2.**
Read with [the product vision](VISION.md), [the architecture registry](../../architecture/modules.json), [the machine-readable gates](../../agents/program.json) and [the immutable research index](../../research/INDEX.md). If old task wording conflicts, this owner-approved curriculum contract takes priority *for product intent and learning-integrity method*; an ADR and explicit owner decision are required to change the mission. Track selection (V2 active, V1 archived) is governed by the 2026-11-15 decision and [`AGENTS.md`](../../AGENTS.md).

## Owner-approved foundation-first curriculum (2026-11-12, V1 — archived)

**Historical V1 official Academy progression:** **F0 learning readiness (engineering diagnostic) → F1 input-dependent learning → F2 identity and copying → F3 formal comparisons and relationships → F4 rules and transformations → K0 alphabet → K1 blending → K2 meanings and semantic relations → sentences and paragraphs.** These are **curriculum stages**, not replacements for delivery gates G00–G08. Earlier directions to start immediately at K0 are superseded *within the V1 program*. For V2, this sequence is reference only; the active track and its lesson selection are governed by [`AGENTS.md`](../../AGENTS.md) and the current owner task.

- **F0 is a diagnostic, not a promotable Academy skill.** Verify output generation and termination, real optimizer updates, a bounded input-conditioned mapping and detection of failed training versus memorization. PR #74 provides this scoped engineering evidence but **does not certify F1 or any other curriculum stage**.
- **F1–F4 are learning stages.** Each requires preregistered, independently withheld exams for new combinations and appropriate counterexamples; measure per-skill/per-class accuracy, task input-dependence, and retention of previously accepted skills.
- **One continuing student:** after a foundational checkpoint is independently accepted, each next lesson updates those same accepted weights. Record immutable parent/child hashes and data fingerprints. Failed mastery or retention means no promotion, no silent reset, and a bounded remediation or design review.
- **Research can explore later stages**, but experimental passes and publicly tuned candidate checkpoints cannot skip prerequisites or graduate an Academy stage. Existing COPY/SAME/POS/routing experiments are developmental findings, not accepted F2/F3 certificates. *(V1 historical; the integrity principle — no research pass graduates a stage — still applies to V2.)*
- **K0/K1/K2 remained required after the foundations** in the V1 program. In V2, the K0/K1/K2 *method* (bounded prerequisites, reuse, retention) still applies, but the specific stage sequence is reference only. F3 formal symbol comparisons are distinct from K2 semantic relationships between concepts.

See [ADR 0005](../architecture/adr/0005-foundation-lessons.md), [the foundation task](../../agents/tasks/FOUNDATIONS.md), [the readiness report](../../research/learning-readiness/REVIEW.md) and [the active queue](../../agents/tasks/NEXT.md).

## Our mission in one sentence

**Develop one project-owned neural student which is progressively educated through small, prerequisite-based lessons, examined for genuine mastery, and then continues learning the next lesson from its existing weights while retaining and reusing earlier knowledge.**

## Curriculum–teacher–student authority

The curriculum guides both teacher and student by defining learning objectives, prerequisite relationships, and mastery criteria. The teacher is responsible for **how the student learns**: instructional method, concept decomposition, pacing, worked examples, illustrations, associations, hints, alternative explanations, and when a verified micro-sequence is ready for a weight update. The student develops capability through its own attempts and native weight updates.

The teacher may adapt the route, but may not silently change the curriculum's destination or mastery criteria. The teacher can recommend an advance; the independent progression and evaluation mechanisms remain responsible for verifying mastery, transfer, retention, and checkpoint acceptance. Student mistakes are diagnostic evidence, never automatically correct training targets.

The provider-neutral decision contract and current implementation boundary are defined in [the Curriculum–Teacher–Student Contract](TEACHER_CONTRACT.md).


The educational design is inspired by the owner's experience in Kenya's 8-4-4 system: kindergarten letter recognition and uppercase/lowercase distinctions; combining letters (`m + a → ma`) and syllables (`ma + ma → mama`); connecting drawn objects and words; sentences and reasoning; and eventually composing original paragraphs by roughly Class 3. The **school structure is the product teaching method**, not a tentative comparison with conventional pretraining. School years/classes express illustrative competency stages, not elapsed model training time. Subjects may progress at different rates.

It is normal to use PyTorch, backpropagation, continued pretraining, fine-tuning, adapters or curriculum-learning techniques. We are not obligated to invent weight updates from scratch. **The neural student itself must be project-owned, trained from its own initialization and independently runnable**; a teacher LLM must never silently replace the student at inference.

## Foundational distinction: reuse knowledge; learn operations through varied examples

**This is Mentra Academy's defining teaching strategy, not a claim of a new optimizer.** The product begins with a project-owned neural student and deliberately teaches small prerequisite competencies. It is not a requirement to pretrain on a large undifferentiated language corpus before the first lesson. Many contemporary LLMs use large-scale next-token pretraining followed by other stages, and some also employ curricula, synthetic exercises or continual-learning techniques; Mentra's intended distinction is its **mandatory progression, explicit reuse tests, continuing student lineage and mastery/retention gates**, not an assertion that all other models are incapable of these methods.

Use the owner's letter-combination example precisely:

1. **Previously acquired knowledge (K0):** the student has demonstrated recognition of `m`, `a` and other letter symbols. Merely encoding them as tokenizer bytes is not mastery.
2. **Illustrate reuse (K1):** `m + a → ma` combines known letters; `ma + ma → mama` then reuses a previously constructed unit and the same combination idea at a higher level. In this lesson `+` means ordered written concatenation, **not arithmetic addition or proof of word meaning**. These examples *show what reuse is intended to accomplish*; correctly repeating them is not by itself proof that the model reused learned representations.
3. **Teach the operation through variation:** demonstrate verified combinations with varied operands, positions and lengths (e.g. `d + a → da`, `b + o → bo`, `k + i → ki`, then unfamiliar syllable pairs). Use scaffolded partial answers and fade hints. Variation aims to induce an abstract, reusable ordered-combination operation rather than a lookup table of taught outputs.
4. **Verify learned generalization:** examine previously withheld combinations and prompt forms, longer or recombined units, and appropriate controls. Prevent overlap of full examples, answer strings used as memorization shortcuts, generator templates/seeds and protected confirmation questions. A correct trained-example output, copied prompt or low next-token loss is not sufficient evidence.
5. **Verify help from earlier knowledge:** test whether the K0-competent student acquires K1 with fewer *new-lesson* examples/steps or better transfer than matched scratch and relevant-control students. Separately count **all** K0 + K1 teaching, diagnostic, replay, evaluator and wall-clock costs. Positive transfer is a measured result, not a guaranteed consequence of giving the two examples.
6. **Accumulate without silent reset:** continue K1 on accepted K0 weights, check K0 retention, keep immutable parent/child checkpoint lineage, and remediate or reject regressions. Later relations, sentence construction and reasoning should reuse verified earlier operators and representations wherever they genuinely help.

**Teach first; then verify.** The two `ma`/`mama` examples illustrate nested reuse. A diverse training set teaches the candidate rule. Independent generalization exams test rule acquisition. Matched transfers test whether earlier learning *caused* better subsequent acquisition. Retention tests determine whether the accumulated knowledge survived. These are **four different pieces of evidence** and should never be collapsed into one accuracy number.

**Scope guardrails:** Do not confuse textual letter concatenation with phonics, grounded meaning or general reasoning. Do not ban standard neural components, supervised learning or all future text-corpus pretraining; change the **teaching protocol** and its verification first. Large licensed corpora are optional later resources for language expansion, not substitutes for the Academy's first competency-specific lessons.
## Non-negotiable learning loop

1. **Load the last accepted student.** Initialize new weights only once at the beginning of a new, explicitly identified model lineage. At each subsequent lesson, continue the same student weights. Never silently train independent grade-sized models and report them as one continually developing learner.
2. **Choose one bounded competency.** The curriculum records a stable ID, subject, prerequisites, lesson dataset provenance/license, tested capabilities and current mastery. Do not present unrelated raw data indiscriminately as the entire curriculum.
3. **Teach and practice.** Train the existing student on that competency; diagnose mistakes and use targeted corrective examples. Record exactly which parameters update, any optimizer reset, training tokens, steps, hardware time and incremental storage. A small review/replay of old examples is permitted only if explicitly declared and accounted for; the stricter no-old-labeled-data claim is a later scientific test, not a ban on making the product learn.
4. **Examine with unseen material.** Freeze and separate train, lesson diagnostics, validation and **sealed independent confirmation**. Test compositional transfer and genuinely new prompts, not copied strings, seen answer lists or the byte tokenizer's ability to encode an alphabet.
5. **Retest previously mastered competencies.** Compare old-skill results before and after every lesson, using eligible untouched exams. A new lesson passes only if preregistered new-skill mastery *and* prior-skill retention criteria pass.
6. **Accept, repair or roll back.** On pass, promote the candidate child checkpoint and record its immutable parent/child hashes, lesson ID, data split hashes, mastery record and cost. On fail, keep the last accepted checkpoint safe, diagnose the fault, and retry within a bounded budget; do not falsify a pass, weaken tests post hoc or erase the negative result.
7. **Advance only by competence.** Move to the next prerequisite-respecting lesson; repeat indefinitely as an aspiration, not a claim of unlimited retention.

**A recovery resume is not a new lesson.** Same-corpus optimizer resumption (which rejects changed dataset hashes) is sound recovery behavior, but does **not** implement the sequential-new-dataset transition. V2 implements a separately named, auditable new-lesson continuation path (see [`AGENTS.md`](../../AGENTS.md) and the V2 continuation code/tests). Never weaken exact-resume integrity checks to achieve it. The archived V1 requirement for this was tracked as G01.2.

## Curriculum progression (V1 stages — first implemented milestones, archived)

The table below records the historical V1 stages and their evidence requirements. It is preserved as reference and as the statement of the learning-integrity method; it is not an active V2 gate sequence.

| Stage | Teaching aim | Minimum evidence before promotion |
|---|---|---|
| **F0: learning readiness** | Verify output/termination, optimizer updates and task-limited input conditioning; calibrate failure/memorization verdicts | Engineering evidence only: **no curriculum graduation or promoted checkpoint** |
| **F1: input-dependent learning** | Learn distinct input-to-output responses and an elementary rule on unfamiliar combinations | Independently withheld input combinations, verified labels, a constant-response control and correct termination |
| **F2: identity and copying** | Copy symbols and short sequences while preserving identity, boundaries and order | Novel combinations, withheld lengths/shapes, per-length results and F1 retention |
| **F3: formal comparisons and relationships** | Learn SAME/DIFFERENT, positional comparisons, order and selecting the requested operation | Balanced positive/negative and conflicting-operation examples, unseen pairs, per-category thresholds and prior-skill retention |
| **F4: rules and transformations** | Learn JOIN, REVERSE, REPEAT and other bounded operations and combine them | Unseen compositions/lengths/contexts, per-operation thresholds and F1–F3 retention |
| **K0 Kindergarten: alphabet** | Recognize 26 English letters, lowercase/uppercase equivalence and difference, order, successor/predecessor and missing letters in sequences | Pre-register a **proposed** ≥95% exact-response target **for every tested skill family**, unseen prompts/letter combinations, meaningful untrained control and no leaked test strings. This target is **not an achieved result**. |
| **K1: blending** | Combine letters into syllables and syllables into simple words, such as `m+a → ma`, `ma+ma → mama`; distinguish copying from composition | Novel combinations, paraphrased prompts **and unchanged accepted F1–F4/K0 competence** |
| **K2: meanings and relations** | Connect symbols/words to explicitly defined text-world objects, categories, properties, actions and their relationships | Unseen entity names and relational chains **plus retention of accepted foundation, K0 and K1 skills** |
| **P1: sentences** | Construct and interpret short sentences about known or newly presented situations | Correct unfamiliar combinations, sentence form and all earlier retention |
| **P2: connected thought** | Combine related sentences and simple explanation or cause-and-effect | Meaning, coherence, transfer and all earlier retention |
| **P3: original composition** | Write a short, coherent paragraph about supplied *fictional* biographical facts (analogous to a pupil composing 'About Myself') | Grounded facts, no invented personal details, clear sequence and all earlier retention |
| **Later competencies** | Mathematics, Kiswahili/English, science, computing, code, reasoning and increasingly complex instructions | Individually preregistered mastery + ongoing retention across subjects |

These examples **define tests to build**, not evidence that Mentra knows letters, can write, or sees/understands real objects. A UTF-8 byte tokenizer already encodes letters; actual learned responses require measured neural weight changes and held-out behavior. True spoken phonics, handwriting and visual grounding require their own real audio/vision capabilities and data; written symbols/ASCII diagrams alone are not perception.

## Instruction method: worked examples → guided practice → independent transfer

**Owner-confirmed pedagogy (2026-11-12):** early writing was taught with a visible worked example followed by practice assignments; mastered symbol knowledge was then used to learn words. Explicit grammatical structure, missing-word exercises and later independent sentence/paragraph writing provide a progression with **fading assistance**. Difficult concepts benefited from logically ordered solutions or a different explanation when the initial example failed. Combining previously learned ideas to solve genuinely unfamiliar problems is the central goal.

All lesson authors and teaching agents MUST implement:
1. **Show/model:** provide a small, independently verified set of clear worked examples and the rule they illustrate. Translation into another language is not required.
2. **Guided practice:** partial solutions (missing letters/words, sentence frames, worked steps), with help gradually removed as competence increases.
3. **Independent practice:** unfamiliar tasks without displayed solutions or merely copied prompts. Verify answers independently and train the same native student on correct targets.
4. **Diagnostic feedback:** distinguish symbol errors, compositional errors, missing prerequisite relationships, grammatical errors and format errors. When stuck, provide **an alternative well-structured explanation or example** rather than endless near-duplicates or leaked exam answers.
5. **Promotion:** give unseen competence exams without hints and measure previous-skill retention. **Do not continue drilling a consistently mastered prerequisite in isolation**; reuse it naturally in later tasks, perform light periodic independent diagnostics, and reteach only on credible regression. No claim of perfectly permanent retention.
6. **Transfer:** require the student to recombine known relationships to solve *new* situations, distinguishing ability from memorized answers.

**Example:** letter/case worked examples → fill missing letters → independent letter manipulation → syllable blending → fill missing sentence words → noun/verb/adjective patterns and relational structure → supported sentence frames → original sentence → coherent paragraph using supplied fictional facts. Explicit grammar terminology may be useful but is not the only way to acquire language.

**Feedback and learning algorithms:** supervised learning uses independently verified correct targets and differentiable prediction loss. Reinforcement learning optimizes behavior against a reward signal; oral correction, writing practice or mathematical error penalties do **not** automatically imply reinforcement learning. No coercion, corporal punishment or anthropomorphic suffering analogies belong in the AI design. Reward-based training is optional, with explicit verifiable objectives and measured risk.

**Data ownership:** agents own lesson dataset design/generation, examples, independent answer verifiers and strict train/diagnostic/validation/sealed-exam separation. An optional teacher model may propose instructional decisions, explanations, illustrations and lesson candidates through the provider-neutral teacher interface. Its proposals must be checked against the active curriculum and learner evidence; any target used for training must have independent verification and provenance. A teacher never substitutes for the student at inference or directly changes student weights. Paid external services require owner approval.

**Human-like forgetting insight:** regression is expected to be possible, but the learner must detect *material* forgetting and protect accepted checkpoint lineages. Track both old-skill performance and **time/examples to relearn** a weakened skill compared with its initial acquisition. Prefer natural reuse and targeted correction to unnecessary exhaustive rehearsal.

## Dataset design: two independent separations

- **Teaching progression:** divide licensed or agent-authored educational examples into competency-specific lessons with prerequisites, controlled difficulty, corrective exercises and versioned provenance. A lesson may mix a small amount of earlier material only if openly declared.
- **Evaluation integrity:** within/across lessons maintain distinct training, diagnostic, validation and sealed-test examples. Prevent lexical/template/structural and generator-seed contamination. Lesson selection may use diagnostics; it may NOT inspect or optimize on sealed test examples.
- Prefer inexpensive deterministic answer verifiers for spelling, case transforms, composition, quantities and formal relations. External teacher-generated explanations are candidate data, not trustworthy facts without validation.
- The owner does not write source code or manually curate files: agents implement the dataset-generation, verification and training tooling. No unapproved paid compute, API keys, storage or source publication.

## Report both progress and failures

At each lesson, publish a **learning report**: student/parent/child checkpoint digests; dataset and source digests; new-skill exact performance; before/after per-prerequisite retention; novel combinations; train/diagnostic/test boundaries; total and marginal training examples, optimizer steps, elapsed time, memory/parameter changes, optional teacher/replay cost; failures and rollback decisions. **Reduced training steps to target are not identical to reduced *total* learning cost**, reduced wall-clock time or an automatically higher learning rate. Label each separately.

### Prior Mentra discoveries MUST remain visible

Our archive contains genuine, task-limited **positive transfer and shorter target-acquisition paths** worth reusing, alongside important negative studies. Do not erase either side in favor of outside literature or celebratory claims:

- In **V0.46-a2**, mixed-pretraining target acquisition was faster than the matched scratch arm for **all six completed paired seeds**. The final verdict was still **INCONCLUSIVE_PRETRAIN** because **four of ten mixed-pretraining runs did not complete** and the additional pretraining examples made the **all-in exposure cost far larger** than scratch. This shows a narrower *post-pretraining acquisition acceleration*, not a proven total-cost breakthrough.
- In **V0.45**, both tested pretrained conditions were **slower than scratch on all ten paired seeds** under that separate protocol. Preserve this negative result and do not generalize the V0.46-a2 finding across tasks.
- **V53/V54** reduced reconstructed verifier-query use in a bounded symbolic graph protocol (from **1,128 to 626** across six calibrations); this is a **component-level checking cost** reduction, not automatically faster neural training.
- The **native modular adaptation PRs #32–#35** included real skill adapters and some positive, small-development-scale transfer, but did not qualify broad generalization or a stable multi-skill continual learner.
- Sequential shared-weight experiments still showed forgetting; keeping separate models/isolated frozen modules is a relevant baseline, not proof of integrated lifelong knowledge. Historical checkpoints may be missing and must never be fabricated.

See [research/INDEX.md](../../research/INDEX.md) and its fixed archive `606169f40461ac0fc3e27b7f38beade5edcd1df1` for primary reports. **Prior successes should inform design; prior limitations should constrain claims.**

## Science is an evaluation standard, not permission to delay the product

- **Mandatory engineering:** actually train the same student on new lesson datasets and measure new acquisition, transfer and old-skill retention from lesson to lesson. Fix weaknesses as lessons progress; do not postpone the learner until research tracks complete.
- **Separate scientific claims:** learning *more efficiently than strong baselines*, retention without old labeled replay across ≥5 skills/2 families, and broad transfer must still be demonstrated using preregistration, matched total costs, independent seeds and hidden exams. Passing one lesson does not establish them.
- **Archived V1 delivery gates (historical reference only):** **G00:** safe authorized agent execution + supervised PR testing. **G01:** native weights AND first actual K0→K1 new-dataset transition/retention. **G02/G03:** expand language/relations through sequential lessons. **G04:** improve targeted teaching. **G05/G08:** qualify stronger cross-skill retention and efficiency. **G06/G07:** develop useful general capabilities and a standalone product. These do not gate V2 work.
- No false 'breakthrough' declarations, no pretending the model has mastered a skill it was not examined on, and no rewriting old official scientific verdicts.

## Concrete next work for agents

Active V2 lesson work is selected from verified, authorized V2 TRAIN data on the continuing V2 student, following [`AGENTS.md`](../../AGENTS.md) and the current owner task. Each lesson must still use auditable new-lesson continuation preserving accepted weights and prior-skill retention, with preregistered criteria and recorded results; do not treat development passes as graduation. Retain architecture ownership under the existing `data`, `curriculum`, `training`, `evaluation`, `artifacts` and `memory` domains; avoid version-number or task-number source filenames. Trusted local agent-runner logs plus independent review may substitute for credit-blocked hosted CI, but never misrepresent hosted checks as passing.

**Archived V1 prerequisite plan (historical, not active):** before K0 alphabet training the V1 program called for diagnosing prior foundation/relationship failures with the readiness instrument, independently qualifying F1–F4 in order, and implementing auditable new-lesson continuation; then independently examining K0 and K0→K1 retention. This sequence is retained only as historical reference and as the statement of the integrity method; it is not a current gate on V2.

**Authority:** owner-approved product intent, not an externally published education standard or proof that human pedagogy produces a particular AI capability.
