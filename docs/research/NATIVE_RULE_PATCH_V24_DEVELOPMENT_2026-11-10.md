# Mentra V24 — bounded rule-patch learning, development-only evidence

**2026-11-10. EXPLORATORY / DEVELOPMENT ONLY; no fresh-seed preregistration or validation yet.** This is a new hypothesis following V23, not a revision of V23's locked code/results or Foundation V1. The current native neural model and XOR expert are trained as in V23, then **frozen**; a bounded symbolic correction layer learns online from current-task labels and may predict revised answers on unobserved inputs.

## Implementation and independence

- `mentra/rule_patch.py` learns a compressed bitset of compatible hypotheses: unchanged neural bank or one of 400 supplied 3/4-literal exceptions. Each new label filters the candidate set. If the original skill is contradicted, it can predict using a **new** compatible rule wherever all surviving alternatives agree, rather than only refusing reuse. The learner retains no labeled observation rows, but it DOES retain a 64-bit queried-state mask, 40 unlabeled pool states, 64 frozen neural predictions and a constant-size candidate bitset; therefore this is not unlimited memory growth.
- A three-distinct-counterexample threshold is an explicit **post-development** safeguard: a solitary false teacher label no longer makes a new patch actionable. Some legitimate rare four-literal rules are withheld; this threshold is **not independently calibrated**. No teacher truth, hidden guard ID, heldout labels or future request coordinates enter the learner's query interface.
- The active policy reranks by global finite version-space disagreement; fixed uses the exact same candidate bank, query budget and hypothetical unchanged labels to precompute a schedule; random shares the candidate/witness budget. An "actionable revised concept" requires a unique non-original hypothesis **and** at least three contradictory current observations. This is finite symbolic rule correction, **not neural weight training or discovering new predicates**.
- The native source/expert weights, earlier PR #26 studies, V23 protocols and Foundation V1 threshold files remain unchanged.

## Actual development results

Three previously inspected native V23 development seeds **49301–49303**, each with 6 correlated hidden guards, eight cases and three policies: **432/432 developmental trials**, exactly 12 ordinary +20 witness labels per policy/case. 41/41 isolated local tests passed (32 prior V23, 9 V24). Total known supervised label presentations/uses across this developmental study **26,784**, including three pretrains. The original full repo CI was NOT run.

Each cell reports correct/answered out of 216 possible requests and confident wrong. The word "development" is essential: these seeds and the three-counterexample heuristic were inspected before any V24 fresh protocol.

| Case | Patch active | Patch fixed | Patch random |
|---|---:|---:|---:|
| UNCHANGED | 199/199, 0 wrong | 199/199, 0 wrong | 66/66, 0 wrong |
| TRIPLE_EXCEPTION | **216/216**, 0 wrong | 202/202, 0 wrong | 192/192, 0 wrong |
| FOUR_EXCEPTION | **156/156**, 0 wrong | 156/156, 0 wrong | 105/105, 0 wrong |
| FIVE_EXCEPTION | 35/36, **1 wrong** | 35/36, **1 wrong** | 11/11, 0 wrong |
| TWO_TRIPLE_EXCEPTIONS | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| ONE_FALSE_WITNESS | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| COHERENT_FALSE | 173/199, **26 wrong** | 173/199, **26 wrong** | 57/66, 9 wrong |
| POST_CERT_DRIFT | 173/199, **26 wrong** | 173/199, **26 wrong** | 57/66, 9 wrong |

The active patch had **18/18 actionable unique revised concepts** in three-literal tasks; **13/18** in four-literal tasks. Fixed had 15/18 and 13/18 respectively. Under V23's verification-only method, triple and four-literal changed-skill cases were **0/216 answered**. This is a concrete improvement in learning a bounded new relationship, NOT general open-world understanding. V24 remains vulnerable to unknown five-literal rules (1 wrong), deceptive feedback (26 wrong) and unseen post-check changes (26 wrong). Under a single corrupt witness, refusing all predictions protects integrity but harms availability.

Development raw JSON is held locally, 432 records, SHA256 `0e9741a9f9b143c7f8d1ea18b14d692e1f3058107b9898177b5c74690ed99b6b`. GitHub has the runnable development study and this documentation, **not a claim that the 432-record raw file was uploaded**.

## Explicit next gate

A V24 fresh study requires a **new**, dated preregistration committed before untouched neural seeds; a study runner that permits fresh seeds only after lock; new tests enforcing teacher-blind partitions and matched budgets; exact Git blob verification; no tuning on reserved scores; matched fixed and verification-only controls; per-seed independent replications, meaningful coverage/safety gates, and full resource accounting. Include false witness, out-of-family, coherent lies and drift, with V23's negative results preserved. Keep PR #26 **draft/unmerged**.
