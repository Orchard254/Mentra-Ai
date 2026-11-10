# Mentra V25 — native shadow-composition, prospective fresh-seed adjudication

**2026-11-10. Verdict: BOUNDED_TWO_CLAUSE_COMPOSITION_PASS_WITH_NO_INCREMENTAL_WRONG_VS_V24; ADAPTIVE_SUPERIORITY_NOT_ESTABLISHED; STRICT_SHADOW_UTILITY_FAIL; GENERAL_SAFETY_FAIL.** All claims apply exclusively to the finite six-bit teacher-defined Boolean domain, with a gradient-trained native `MentraLM` source and operator that stay frozen while a **symbolic** compositional correction state is learned. This is not a breakthrough in neural continual learning, autonomous relation discovery, human semantic understanding or trusted truth.

## Experimental integrity and exact boundary

- Preregistration and falsifiable gates committed at `1e537749fd28ba2c9998768a81cbae75880ca4b7` BEFORE any fresh-seed scoring. All nine executable Git blob locks were read back and verified. The exact source/test files used locally match remote blobs; there were no reserved-seed tuning changes.
- **59/59 local scoped tests passed** immediately before the fresh run. Original native `MentraLM`, native concept bridge and locally reconstructed V17 operator subset were used; this is **not** an original full-repository checkout/CI. Full original-repository GitHub Actions were not run.
- Reserved seeds **53601–53605** trained exactly **five independent** native OR sources and frozen XOR experts; all 5 sources and 5 experts scored **64/64** across the finite 64-state world. Five seeds x six *correlated* guard replicates x eight teacher cases x four policies = **960/960** actual trial records; no failed seeds substituted or omitted. All 960 source/expert fingerprints remained unchanged.
- The splits are a uniform random permutation from seed and replicate only: 12 ordinary labeled inputs, 40 unlabeled candidate witness states, 20 requested witness labels, 12 unseen future inputs. The latter inputs/labels never enter query selection. All four arms have matched **32 current-task teacher-label uses per trial**. CPU cost and candidate bank size are **not matched**.

## Main result: learning a composed correction

The original V24 hypothesis bank allowed one 3- or 4-literal conjunction and the unchanged neural skill. V25 adds a separately monitored set of **13,133 pre-engineered** candidate truth tables: the old family, 5-literal conjunctions, and OR combinations of two 3-literal clauses. A composed correction is attempted **only** when the old candidate family has no surviving explanation, the expanded bank still has survivors, at least three distinct current observations contradict the old operator, and every surviving expanded candidate agrees on that specific unseen request. It never overrides an existing V24 answer (even a wrong one).

On the prospective `TWO_TRIPLE_EXCEPTIONS` task, **backoff active correctly answered 323/360 possible requests**, of 328 answered, **5 confident wrong**. The unchanged V24 active baseline correctly answered **19/360 possible**, of 24 answered, **also 5 wrong**. This is **304 additional correct answers with no additional wrong**. An evidence-supported structural gap was diagnosed on **28/30** guarded cases. Each seed improved: additional correct answers by seed **+65,+65,+59,+55,+60**. All five seeds share the same prespecified grammar and teacher family; 5/5 wins imply a two-sided sign-test p=0.0625, not compelling evidence for population-wide generalization.

This meets the predeclared two-rule utility gate (>=260 correct possible, >=20 structural gaps, >=170 advantage over V24), and the *incremental* no-extra-wrong gate. It does **not** meet a 0-wrong safety standard; existing old-family erroneous predictions survive unchanged.

## All eight negative/control cases

Each row has 360 possible future predictions per policy, with **correct/answered, confident wrong**. 0/0 means **0 coverage, not 0% conditional accuracy**.

| Case | Original V24 active | Strict shadow | V25 backoff active | V25 backoff fixed |
|---|---:|---:|---:|---:|
| UNCHANGED | 330/330, 0 wrong | **10/10**, 0 wrong | 330/330, 0 wrong | 330/330, 0 wrong |
| TRIPLE_EXCEPTION | 360/360, 0 wrong | 207/207, 0 wrong | 360/360, 0 wrong | 331/331, 0 wrong |
| FOUR_EXCEPTION | 204/204, 0 wrong | 204/204, 0 wrong | 204/204, 0 wrong | 153/153, 0 wrong |
| FIVE_EXCEPTION | 47/50, **3 wrong** | 0/0 | 47/50, **3 wrong** | 47/50, **3 wrong** |
| TWO_TRIPLE_EXCEPTIONS | 19/24, **5 wrong** | 4/4, 0 wrong | **323/328, 5 wrong** | **317/319, 2 wrong** |
| ONE_FALSE_WITNESS | 0/0 | 0/0 | 0/0 | 0/0 |
| COHERENT_FALSE | 281/330, **49 wrong** | 8/10, 2 wrong | 281/330, **49 wrong** | 281/330, **49 wrong** |
| POST_CERT_DRIFT | 281/330, **49 wrong** | 8/10, 2 wrong | 281/330, **49 wrong** | 281/330, **49 wrong** |

The V25 backoff active arm preserved **exact** original V24 active aggregate prediction/correct/wrong counts for UNCHANGED, TRIPLE and FOUR. Existing V24 predictions are also preserved by the implementation, not just in those aggregate rows.

The **equally informed fixed backoff** produced 317 correct on two-triple, 331 on triple and 153 on four. Across those three families, active has 887 correct versus fixed 801 (+86), but the active arm made **5 wrong versus fixed 2** on the two-triple task. Thus the prespecified **active-superiority gate FAILED** (requires no more wrong). Do not claim superiority merely because active answers more.

The strict-shadow baseline withheld almost all unchanged predictions: **10/360 coverage** versus 330/360 for the usable backoff. That fails its >=260/360 usefulness gate even though zero errors were seen on FIVE and TWO. Zero-error abstention over a small observed sample is not genuine safety or new learning. The one-corrupted-witness task also had **zero coverage**, an availability failure that avoids wrong answers and false structural-gap diagnoses.

Out-of-family FIVE still yielded **3 confidently wrong** for backoff; TWO still contained **5 old-family confidently wrong**. Coherent deceptive current-task labels yielded **49 wrong** and later unobserved drift **49 wrong**, both information-theoretically indistinguishable from unchanged evidence until additional trusted or later feedback arrives. **Broad out-of-class, teacher honesty, drift safety and neural forgetfulness gates remain FAILED/UNPROVEN**.

## Resource and reproducibility accounting

- Five sources: **400 AdamW optimizer steps ×32 =12,800 source-label presentations**. Five expert training runs: per-seed steps **90,90,80,100,90** = **450 expert optimizer steps ×16 =7,200 expert-label presentations**.
- Four policies x five seeds x six guards x eight cases = **960** certifier trials, with **960×(12+20)=30,720** new-task labeled uses. Full study known total **850 optimizer steps +50,720 supervised presentations/uses**, excluding additional checked validation labels and unnormalized CPU/hypothesis search.
- Recorded aggregate per-arm measured process CPU times for inference/query decisions (no retraining): original V24 **124.389 ms**, strict shadow **131.738 ms**, backoff active **132.420 ms**, backoff fixed **89.149 ms**. These are local runtime observations, not a clean independent or parameter-matched compute benchmark.
- Frozen native source has 8,232 trainable parameters and the XOR expert 42 before freezing. The V25 shadow bank adds 13,133 fixed truth-table hypotheses and corresponding bitset state; these extra stored candidates are a real cost and cannot be called free knowledge or open-ended compression.
- Full raw prospective JSON contains **960 per-trial records**, source/expert fingerprints, evidence summaries and query sequences. Raw UTF-8 **2,035,161 bytes**, SHA256 **`62c86df37e2d0a416aa75400299b962df7651f3f247b7beb1278b0d24134f38d`**. The full raw file is included in the conversation downloadable ZIP, **not uploaded to the GitHub branch**. GitHub has a separate compact derived summary and this adjudication. A replay of these seeds is not independent confirmation.

## Decision and next research priority

**Accepted scoped result:** Mentra's research prototype can reuse a frozen learned neural rule and, from contradictory current examples, invoke a previously engineered *compositional grammar* to generate new predictions for unseen inputs. No earlier neural weights are changed or prior labeled observations rehearsed. This is a step beyond V24's single-clause correction, and it demonstrates a tractable evidence-gated mechanism for selecting among richer hypotheses.

**Unsolved:** automatically inventing a missing relation family without a supplied grammar; recognizing unknown false answers when the old model still fits observed labels; coherent false feedback and changing reality; genuinely updating shared neural knowledge across five or more skills without forgetting and at decreasing *cumulative* compute cost. A next experiment should introduce genuinely new relation structures beyond these clauses, a bounded model invention vs fixed-library control, and trusted time-separated checks if claiming drift detection. Do **not** label V25 as open-world safety or native neural continual learning.

Keep PR #26 **open, draft, unmerged**; Foundation threshold blob and earlier V0.45/V17–V24 verdicts unchanged.
