# Mentra V26 — bounded compositional program induction (development only)

**2026-11-10. EXPLORATORY / DEVELOPMENT ONLY.** Following V25's hand-enumerated 13,133 truth-table library, V26 searches an explicitly provided *generic* Boolean expression language using bottom-up semantic deduplication and a minimum binary-gate-length preference. The engine is NOT discovering a new primitive, a new sensor/feature, new semantic meaning, or new neural weights. The trained native MentraLM source and XOR expert are frozen throughout.

## Implementation

- `mentra/circuit_invention.py` adds `CircuitInventionPatch` on top of V25's `ShadowBackoffPatch`. New candidate expressions are compiled from signed literals of six input bits, constants, and generic AND/OR/XOR operations, at most **three binary gates**. Exactly **14 leaf, 150 one-gate, 2,280 two-gate, 33,910 three-gate** unique Boolean functions = **36,354**. All functions are generated *independently of labels* before version-space filtering; no teacher-specific parity or XOR-pair template is embedded in the learner.
- V26 invokes circuit inference ONLY when both V24 and V25 hypothesis families have no surviving explanation, there are at least four distinct counterexamples to the old frozen expert, and 12 ordinary +20 witness observations are complete. It selects the shortest consistent program-cost stratum and answers only when all minimal-cost consistent functions agree. On all previously answered V25 inputs, it retains the identical answer (including a possible V25 mistake).
- V26 retains a 64-bit mask of observed inputs and a 64-bit mask of disagreement labels; it does not retain raw chronological labeled rows. It also stores a frozen neural output bank, witness candidate IDs, version-space masks and the cached generated circuits. This is not zero-memory or zero-compute. No future-request coordinates or labels enter question selection.
- `mentra/circuit_invention_study.py` compares four matched arms: V25 fixed, V26 synth fixed, V25 active, V26 synth active. Every arm sees the same independently random 12 ordinary states, 40 unlabeled witness candidates, 20 witness labels and 12 unseen requests for that seed/replicate/case. The fixed schedules are identical between V25 and V26, likewise the active schedules. All experiments share the same trained native source/expert within a seed; six guarded replicates are correlated.
- Twelve cases: UNCHANGED, TRIPLE_EXCEPTION, TWO_TRIPLE_EXCEPTIONS, PARITY3, PARITY4, XOR_PAIR_AND, PARITY5, HASHED_RANDOM, FIVE_EXCEPTION, ONE_FALSE_WITNESS, COHERENT_FALSE, POST_CERT_DRIFT. Novel parity and pair-XOR relations are beyond V25's fixed candidate truth tables. Five-input parity needs four XOR gates and lies outside V26's <=3 gate bound. Random labels, coherent dishonesty and unseen drift are explicit negative controls.

## Local developmental results only

New *development* training seeds **53701–53703**, three independently trained native OR sources and 42-parameter XOR experts, each 64/64 on all 64 six-bit states. 3 seeds ×6 correlated guards ×12 cases ×4 arms = **864/864** development trial records. The local source is the exact original remote native model/bridge, with the matching necessary V17 expert API subset; full original repo CI unrun.

**73/73 local scoped tests passed**, comprising 14 new V26 and 59 earlier related tests. Input splitter and teacher logic remain independent; no future request or heldout teacher truth was leaked into learner. Development raw JSON **983,377 bytes** SHA-256 `8a8eef72256cbb35737e6df1c2d92b862e10523539250ada42047a8a50ab1ad9`, saved locally as a conversation artifact and NOT claimed as GitHub-uploaded raw evidence.

Each cell is correct/answered (wrong), out of 216 possible requests per case and arm:

| Case | V25 fixed | V26 synth fixed | V25 active | V26 synth active |
|---|---:|---:|---:|---:|
| PARITY3 | 0/0 (0) | **210/210 (0)** | 0/0 (0) | **210/210 (0)** |
| PARITY4 | 0/0 (0) | **204/204 (0)** | 0/0 (0) | **204/204 (0)** |
| XOR_PAIR_AND | 46/58 (**12**) | **186/198 (12)** | 46/58 (12) | **186/198 (12)** |
| UNCHANGED | 187/187 (0) | 187/187 (0) | 187/187 (0) | 187/187 (0) |
| TRIPLE_EXCEPTION | 214/214 (0) | 214/214 (0) | 216/216 (0) | 216/216 (0) |
| TWO_TRIPLE_EXCEPTIONS | 202/202 (0) | 202/202 (0) | 202/202 (0) | 202/202 (0) |
| PARITY5 / HASHED_RANDOM | 0/0 (0) | 0/0 (0) | 0/0 (0) | 0/0 (0) |
| ONE_FALSE_WITNESS | 0/0 (0) | 0/0 (0) | 0/0 (0) | 0/0 (0) |
| COHERENT_FALSE / POST_CERT_DRIFT | 163/187 (**24**) | 163/187 (**24**) | 163/187 (24) | 163/187 (24) |

FIVE_EXCEPTION also had 0 coverage on these development seeds; this must NOT be generalized as reliable out-of-class safety. V26 and V25 active/fixed agree on the three novel cases: **no adaptive question-selection advantage** in this developmental comparison. The prototype's additional synthesis can produce new correct answers on disjoint requests, but it **retains all 12 wrong V25 predictions** on the XOR-of-pair-AND task. Coherent false feedback and later drift remain impossible to detect from indistinguishable pre-evaluation evidence.

## Explicit cumulative cost

Three native sources: 240 optimizer steps / 7,680 label presentations. Three learned XOR experts: 270 optimizer steps / 4,320 presentations. Current case-policy supervision: 864×32 = **27,648 current-label uses**. Total known **510 neural optimizer steps and 39,648 supervised presentations/uses**, excluding supplementary supervised validation. V25 fixed policy had 129.81 ms aggregate measured process CPU time over 216 trials versus 326.99 ms for V26 fixed (2.52×). V25 active: 165.9 ms versus V26 active 339.13 ms (2.04×), both affected by local cache warm-up, not an independently controlled compute benchmark. The extra circuit library and CPU cost must not be hidden.

## Next gate

Lock and verify exact executable hashes, new fresh seeds **53801–53805**, conditional utility and non-regression gates, corruption/unknown-rule negative controls and all cost accounting BEFORE evaluating the fresh seeds. Publish the raw records with a checksum, retain all failures and keep PR #26 draft/unmerged. Future research must go beyond the provided Boolean operator language and teach shared neural representations across multiple sequential skills.
