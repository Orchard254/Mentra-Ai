# Diagnosis: two-hop reasoning pilot failure (2026-11-23)

Read-only investigation of why the accepted student `98cec6c3…` scored 0.083 on the preliminary
two-hop pilot (`MULTIFACT_SMOKE_RESULT.md`). No training, no checkpoint/ledger/src changes,
no promotion. Two compact diagnostic scripts: `twohop_diagnose.py`, `twohop_diagnose2.py` (temp).
Accepted student verified intact (SHA ok). **Evidence and hypotheses kept separate.**

## 1. CONFIRMED implementation observations (evidence)

| Check | Finding |
|---|---|
| Pilot reproduces | exam exact = 0.0833 (matches the 0.085 smoke). 117/120 terminated; 0 empty. |
| Dataset labels | Logically correct. "yes": A is a young B; B is a C ⟹ A is a C. "no": A is a young B; C is a B ⟹ A is not C. No label error. |
| Class balance | 103 yes / 97 no — balanced. Constant predictors at chance. Not a confound. |
| Train/eval separation | Two-hop nonce items use disjoint seed 2201; zero overlap with exam sets. Fine. |
| Tokenization | Nonce words (e.g. `hog`) tokenize fine (21-token prompt, no truncation). `yes.`=[125,1328], `no.`=[316,50]. |
| Scoring path | `exam()` prompt = text + `"\n"`, expected = `"yes."`/`"no."` (with period) — consistent with training format. |
| **Diagnostic-only format artifact** | The smoke's raw-gen peek used the prompt WITHOUT the trailing `"\n"` and got immediate EOS. With the exam's `"\n"` the model gives non-empty (wrong) answers. So the earlier claim "model emits EOS/abstains" from that peek was a format artifact of the peek, not the model's exam behavior. The exam itself is not broken. |
| Prediction distribution | Dominated by abstention templates (`I do not yes.` 36, `I do not know.` 10) and unrelated domain words (`drinking.` 15, `healing.` 3); correct forms rare (`yes.` 12, `no.` 3). Model answers confidently but with the WRONG answer kind. |

## 2. What the model did / did not learn (evidence)

| Probe | Result |
|---|---|
| Understand each individual fact | **NO.** One-hop on the SAME nonce words: `"X is a Y. What is X?"` → 0.00; `"X is a young Y. What is X?"` → 0.00. |
| Retain info from both facts | Not assessable at answer level — the first fact already fails. (Nonce binding itself works: see below.) |
| Connect two relationships | Not demonstrated; the single-hop prerequisite is 0.00. |
| Select correct answer | `yes`/`no` are emittable (model outputs them elsewhere), but here first-token argmax is `"I "` (17/30); P(yes-first)=0.096, P(no-first)=0.035. Output choice is a symptom, not the root. |
| Nonce handling in a LEARNED form | **WORKS.** Trained `"X is used for P"` form on the SAME nonce subjects → 1.00. Word-class on same nonce → 0.90. |

## 3. Earliest demonstrated failure point (evidence)

**At the first hop — the input/representation of the `"is a"` / `"is a young"` category-membership relation.** Decisive contrast, identical nonce subjects:
- trained relation `"X is used for P"` → **1.00**
- novel relation `"X is a Y"` (one hop) → **0.00**
- novel relation `"X is a young Y"` (one hop) → **0.00**

The copula/category relation and `"young"` template are absent from the accepted student's TRAINING data (its fact lessons use `context_facts` "X is used for P"). A verbatim `"is a"` template exists in current-tree scripts `sanitize_kicd.py:72` / `kicd_lineage.py:97` ("In this lesson, {w} is a {c}. Name the group for {w}."), but these are sanitization/KICD-lineage artifacts, not part of the V2 student's training or evaluation. CORRECTION (2026-11-23): an earlier draft said category forms appear "only in a different, archived lineage" — that was UNVERIFIED. Read-only archive search (commit `606169f…`, all 408 blobs) found NO category/hypernym/"is a" experiment in the archive; the template is current-tree only. The student never learned this relation, so it cannot bind even one such fact, let alone chain two. Chaining was never reached.

## 4. Distinguishing failure types

- **INPUT / relation coverage — CONFIRMED, earliest.** The relation type is out-of-distribution; trained-form 1.00 vs novel-form 0.00 on identical nonce subjects isolates this cleanly.
- **REPRESENTATION — downstream of input.** No evidence the model forms a usable A⊂B relation; nonce words themselves bind fine (0.90/1.00 in learned forms), so this is relation-specific, not token-specific.
- **COORDINATION — not reached / not demonstrated.** Cannot be tested while single-hop is 0.00.
- **OUTPUT — symptom only.** The model can emit `yes`/`no` in-distribution; abstention dominates here because the relation is unknown. Not the root cause.

## 5. Hypotheses (unconfirmed, for the record)
- H1: teaching the one-hop `"is a"` relation would make the two-hop exam learnable. Untested.
- H2: even with the relation taught, two-hop *chaining* may still fail (consistent with the closed-set binding result and copy ceiling). Untested.
- H3: the "no" case requires understanding that two siblings under B are not parent-child — a harder distinction than pure transitive "yes". Untested.

## 6. Is another experiment justified?
**Not the two-hop chaining test as written** — it assumes a prerequisite relation the student does not have, so it would mostly re-measure the same first-hop failure. The prerequisite must come first. A bounded *one-hop category-relation* lesson (teach `"is a"/"is a young"` with nonce words, held-out exam, then re-test two-hop) is the only justified experiment, and it is a real in-lineage training run requiring its own pre-registration and owner approval. Until then, Option A (honest closed-set scope) stands.

## 7. Estimated CPU cost (not incurred)
Based on measured scratch runs (~430 s / 2000 steps at batch 32, 2 threads) and the fact that lesson scripts use batch 8 with several thousand rehearsal rows:
- One-hop prerequisite lesson, 1 seed, ~1500–3000 steps: roughly **15–40 min** wall-clock on CPU.
- With a 3-seed robustness bar: roughly **45–120 min**.
No cost has been spent; awaiting approval.
