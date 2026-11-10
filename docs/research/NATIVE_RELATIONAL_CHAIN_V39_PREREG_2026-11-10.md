# Mentra V39 — preregistered six-skill native relational chain and nonlinear-composition challenge

**2026-11-10.** Continue on draft/unmerged PR #26, branch `research/concept-formation-v1-2026-11-09`. This protocol must be committed, and exact local source/test Git blob hashes verified from GitHub **before** running reserved 59301–59305 seeds. Never edit frozen Foundation thresholds, V0.45–V38 adjudications, or prior checkpoints. No prior concept-v1 learning or genuine natural-language understanding is claimed.

## Goal and scientific question

The V38 extension of a known AGENT rule to new words succeeded with frozen embedding rows, but did not learn a different semantic relation. V39 tests **six sequential task definitions across three rule families**, with a constant human-specified synthetic language and externally supplied teacher labels.

Tasks: `AGENT`, `PATIENT` (role family), `NEGATION_SWITCH` (choose AGENT unless negated), `VERB_SWITCH` (choose AGENT on even verb ID), `TEMPORAL_XOR` (choose AGENT when negation XOR past), and `COMPOSED_XOR` (choose AGENT when parity(verb) XOR negation XOR past); otherwise select PATIENT. These last two tasks are **Boolean-composition** challenges. The model receives **only a five-position pointer target** computed by the teacher; **no formula, factor bit, or intermediate targets** are supplied to its learning loop. Syntactic slot indices, task ordering, finite vocabulary and output format are engineered. A fixed task-specific route ID, rather than free-text instruction, identifies each task. Current-train inputs are identical across tasks and have different labels; teacher labels are not visible in advance.

## Data and measures

Independent fresh initialization seeds `59301,59302,59303,59304,59305`; previously observed developmental seeds `59201–59203`, not counted as confirmation. Within each seed, fixed balanced per-pair train 256, val 96, test 128; complete directed noun pairs are disjoint across splits. All six skills see the same input partitions. Every native model uses the **exact repository `mentra/model.py` blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`** (1 layer, 2 heads, 24 dimensions). Each trained stage runs **200 AdamW steps ×32 current-task training presentations**, learning rate 0.012, validation every 20 steps. First two consecutive >=95%-validation checkpoints record stable mastery; no early stopping. Post-stage tests on all earlier tasks are **read-only**, never used for gradients. Measure final tests, first mastery (right-censor >200), old-task losses relative to immediate acquisition, per-stage cost/parameters, source+new cumulative cost, and whether previous route parameters changed. Zero replay of earlier labels in later optimizers.

## Five prospectively fixed arms

**Identical 200-step budgets, fresh seeds and teacher-defined tasks.**

- `frozen_routes`: train the original native Transformer and 624-value AGENT route at Stage 0; freeze both. For each new task, add/train a 624-value linear pointer adapter, preserve prior route weights exactly.
- `plastic_no_replay`: same source initialization, old routes frozen, but update the shared native Transformer and new route using only current-task labels.
- `scratch_independent`: independent random native Transformer plus 624-value route per task; no old skill retention available. Match current examples and full steps. Scratch costs are each task separately; a scratch portfolio would store all six independent copies.
- `frozen_composer`: source identical; then add/train a **larger nonlinear MLP** per task from frozen native hidden vectors at preselected syntactic positions 1,3,5,6 (96 features, 32-dimensional hidden, two pointer outputs). Does not receive teacher bit features. Old native and all old modules frozen.
- `scratch_composer`: for each new task, independently train native source and equally sized nonlinear module from scratch on current data; this is the capacity-matched comparator for `frozen_composer`, with no prior skill retained.

The nonlinear module has **substantially more parameters** than the 624-value linear route. Never attribute an MLP capacity effect to transfer without comparing against scratch MLP.

## Prespecified pass/fail / reporting

1. **Integrity:** Python 3.13.5 + PyTorch 2.10.0+cpu focused **17/17 tests** pass and remote blob locks match local tested bytes before fresh; five distinct fresh seeds; no seed substitution/retry or source modification after looking at reserved results. Publish exact run deviations, raw JSON SHA-256, and original-repo CI status separately.
2. **Source acquisition:** all 5 source learners reach >=95% 128-example source heldout, else no transfer claim.
3. **True novel chain gate:** one transfer arm (frozen linear or frozen composer) must achieve >=95% heldout at *all six stages* on at least **4/5** fresh seeds, including the two XOR tasks; <=95% on XOR alone is not equivalent to acquiring the full chain. Report full five-seed counts and per-stage scores. This is the hard acquisition gate.
4. **Forgetting/retention:** previous knowledge retention requires 0/5 loss of previously correct heldout answers in **every** seed for the primary frozen arms, plus immutable old native and route/module hashes. A good retention score alone cannot satisfy the acquisition gate.
5. **Learning-cost advantage:** same 200-step fixed budgets mean none may claim actual optimizer-step savings. Report first two-stable-checkpoint mastery (censor >200) and unique current labels; transfer is called marginally faster only if it reaches two-stable validation mastery on all five new tasks and has earlier checkpoint than its matched-capacity scratch control in >=4/5 fresh seeds. Pretraining at stage 0 always counts toward cumulative cost, as does each newly allocated route.
6. **Negative controls:** plastic no-replay can forget; record exact old correct answers lost and new accuracy. Scratch old retention is N/A. Composed tasks must not be solvable by any one of verb, voice, negation or tense alone, checked exhaustively in unit tests. Never claim general compositional reasoning outside this supplied six-task Boolean grammar.
7. **Next-step research decision:** if XOR tasks cannot be mastered, label the mechanism **NOT_SUITABLE_FOR_COMPOSITION**, preserve negative finding, and focus next on learning reusable semantic factors before relation combination, rather than simply increasing model size.

## Development results (inspected before prereg)

Three development seeds at exact 200-step cap:

| Arm | New five-stage heldout /1,920 | Forgotten previously correct /1,920 |
|---|---:|---:|
| frozen_routes | **1,068/1,920** | **0** |
| plastic_no_replay | **1,262/1,920** | **531** |
| scratch_independent | **1,242/1,920** | N/A |
| frozen_composer | **1,123/1,920** | **0** |
| scratch_composer | **1,383/1,920** | N/A |

These dev findings show notable weakness in XOR/conditional tasks. The goal of fresh seeds is independent replication, **not post-hoc search for a success claim**. Use failures for next version design, not to modify this protocol. Complete raw development JSON and original test logs are preserved.

**Locked source file SHA-1 values to verify before fresh:**
- `mentra/native_relational_chain.py`: `c0a01d17c0fa1a23eeea762081b0f8932aad4616`
- `mentra/native_composed_transfer.py`: `66a0287bd09db14139597512a0d4e5a92227d244`
- `tests/test_native_relational_chain.py`: `0f4afea899ae8c0a793db9ce62ae20b0a317e5a9`
- `tests/test_native_composed_transfer.py`: `89abe4f166b038bdfba8dda925fe65e958fb2f78`

**No V39 fresh result has been observed or implied by this preregistration.**