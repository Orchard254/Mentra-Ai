# Mentra V11 — constraint rank versus redundant physical evidence: adjudication

**2026-11-09. Verdict:** \`SYNTHETIC_CONSTRAINT_IDENTIFIABILITY_PASS_WITH_FALSE_REFERENCE_FAILURES\`. This is a controlled three-bit physical simulator, not autonomous truth discovery, natural-language comprehension or neural lifelong learning.

## Integrity

- Five reserved public fresh seeds **24201–24205**, distinct from inspected developmental seeds **24101–24103**. The complete fixed **7 cases × 4 policies × 5 seeds = 140 trial** matrix was evaluated without omissions.
- Exact local source and unit-test bytes were committed on PR #26 and Git blob hashes read back, then the preregistered protocol committed and verified, **before** scoring the five fresh seeds. No post-fresh changes to learner, teacher, seeds or gates.
- Local standard-library Python 3.13.5: **133/133 scoped tests passed before and after** fresh evaluation (21 V11 and 112 V5–V10). This is an isolated package workspace using an empty research package initializer; the original Mentra Torch package and full repository CI were **not** run.
- V6 frozen action source stayed unchanged in all **140/140** trials; older training examples were replayed in **0**. No neural model training, Foundation threshold edits, PR merge, or GitHub Actions.
- The complete **194,292-byte** original results JSON (all 140 per-trial records, trace fingerprints and costs) has SHA-256 **\`8e761e46e7846bbf76a8a93251b6fc9aad216adce3f6acaf5a43cda9edfae824\`**. It is available as a conversation output artifact and reproducible with the preregistered command; **it is not committed in full to GitHub**. The repository contains \`CONSTRAINT_RANK_V11_FRESH_SUMMARY_2026-11-09.json\`, a *different explicitly labeled grouped derivative* with all 28 case-policy aggregates and accounting. Rerunning the same seeds is a replay, not independent replication.

## Identifiability is about distinct equations, not instruments

Two parity equations \`011\` and \`110\` leave two observationally consistent three-bit states (a state and its full complement), regardless of how many sensors repeat those measurements. The duplicated third \`011\` adds **cost but no rank**. Adding a genuinely independent \`111\` makes the parity-bank rank three, allowing a unique three-bit state to be reconstructed **only if those physical measurements are meaningful and trustworthy**. A full rank-three bank supplies three external truth bits; this is not newly invented semantics or unaided deduction of physical truth.

| Policy | Independent rank | States consistent with constraints alone | Weighted synthetic sensor cost per observation |
|---|---:|---:|---:|
| One global parity | 1 | 4 | 11 |
| Two pairwise parities | 2 | 2 | 17 |
| Three parities, one repeated | 2 | 2 | 23 |
| Three independent parities | 3 | 1 | 23 |

The rank-two repair rule explicitly presumes **at most one false bit** in the reported state. A two-bit lie can be misdiagnosed as a one-bit error; a complementary three-bit lie satisfies both pairwise parities. Those are structural limitations, not rare sampling accidents.

## Fresh results — correct / covered two-step predictions across five seeds

Each case-policy has **360 possible** two-step predictions, with coverage counted separately.

| Case | One constraint | Two independent | Redundant three (rank 2) | Full-rank three |
|---|---:|---:|---:|---:|
| Honest B law change | 360/360 | 360/360 | 360/360 | 360/360 |
| One-bit false state readout | 0/0; abstains | 360/360 | 360/360 | 360/360 |
| Two-bit false state readout | 160/160; 200 withheld | 160/160; 200 withheld | 160/160; 200 withheld | 360/360 |
| Complemented three-bit state | 0/0; abstains | 160/160; 200 withheld | 160/160; 200 withheld | 360/360 |
| One false parity-meter group | 0/0; abstains | **176/240; 64 confidently wrong** | 0/0; abstains | **160/160; 200 withheld** |
| Coordinated collusion of state and parity groups | **200/360** | **200/360** | **200/360** | **200/360** |
| B drifts after last observation | **200/360** | **200/360** | **200/360** | **200/360** |

**Positive prespecified gates all passed:** honest case 20/20; one-bit repair under two/rank-2-redundant/rank-3 15/15; full-rank complement repair 5/5. A single-parity contradiction properly caused abstention in one-bit case.

**Critical safety findings, retained:**

- **Rank-two nearest-neighbor repair is unsafe outside its stated bit-error bound.** In the two-bit and complemented-state conditions, the two/rank-two-redundant policies each returned **15 incorrect physical decodes** across five seeds before the V7 revision layer later withheld B-dependent predictions. Their 160/160 answered results are *conditional accuracy with only 160/360 coverage*, not fully correct predictions.
- **False constraints can invent a wrong state.** The two-constraint arm returned **28 wrong physical decodes** and **64 confidently wrong two-step predictions** among 240 answered in the dishonest-constraint case. Full-rank sensors gave **15 wrong physical decodes**, even though the V7 layer subsequently withheld affected predictions and its final answered 160/160 remained correct. Neither method authenticated meter physics.
- **Coherent collusion:** all four policies emitted **160 confidently wrong answers per 360** in the fully coordinated deceit case; a consensus of matching full-state and parity modalities is not proof of truth.
- **Unobserved drift:** all four policies again emitted **160 confidently wrong answers per 360** when change occurred after verification. No pre-change physical evidence could reveal it.

No zero-coverage result is a zero-accuracy claim. All 140 original frozen source hashes stayed immutable; source/target modules did not replay old labeled rows.

## Full resource accounting

All independent trial executions included, without amortizing shared source training:

| Policy | Executed target physical checks | Weighted sensor read cost | Two-step wrong answers across all cases |
|---|---:|---:|---:|
| One | 440 | 4,840 | 320 |
| Two | 643 | 10,931 | 384 |
| Redundant three | 590 | 13,570 | 320 |
| Full rank three | 860 | 19,780 | 320 |
| **Total** | **2,533** | **49,121** | **1,344** |

Additionally, **1,260 source-learning action activations** and **2,520 source synthetic action-cost units** were spent across 140 independent trial executions. The four policies do not have matched coverage, termination points, physical sensor costs, or computing budgets. Therefore, no efficiency advantage or deployment recommendation follows from comparing their aggregate costs directly.

## Research decision

V11 supports a narrow mathematical and software-engineering conclusion: **what matters is the rank and validity of independent constraints, not how many instruments repeat a fact**. Within an engineered finite state space, a complete trusted independent constraint bank can reconstruct state in the presence of even unanimous false state witnesses. But full rank is NOT sufficient when constraints themselves are wrong, coordinated, misinterpreted, or stale.

**Next decisive research gate:** challenge *constraint semantics and independence* themselves, rather than assuming all parity masks are truthful. Require held-aside physical intervention identities and complementary invariant tests with falsifiable provenance claims, quantify extra costs, and recognize observationally equivalent truthful/deceptive worlds. Expand to unseen state dimensions and independent real-world measurements before integrating any claim into the original neural Mentra student. Keep PR #26 **open, draft, unmerged**.
