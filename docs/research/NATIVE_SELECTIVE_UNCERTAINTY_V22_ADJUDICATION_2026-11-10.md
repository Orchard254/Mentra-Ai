# Mentra V22 — request-scoped selective uncertainty: fresh-seed adjudication

**2026-11-10. Verdict: REQUEST_SCOPED_COVERAGE_GATE_PASS; NO_ADAPTIVE_SUPERIORITY; OUT_OF_CLASS_AND_DISHONEST_FEEDBACK_SAFETY_FAIL.** This is a finite, transductive reuse-certification study using a real gradient-trained and frozen native MentraLM source and a frozen XOR expert, **not neural lifelong learning, arbitrary operator discovery or reliable external truth**.

## Pre-registration, integrity and evaluation order

- Development only: seeds **48301–48303**; **325/325 scoped tests passed** with the original `mentra/__init__.py`, `mentra/model.py`, and tokenizer reconstructed locally, not the full original repository checkout.
- Research source, teacher, and tests were committed to draft PR #26 and independently fetched from GitHub **before any reserved seed was scored**. Exact original Git blobs: learner `6dc838e28d80e4ff2599eb20c41e6ad3feb8378c`, study `4198b4b54b8f1a3438a98827a38689bfa7d4c709`, tests `f807be5b96ff51eed620c99b12d9adc7463a3b54`. The dated preregistration was also committed before evaluation. No executable edits or threshold changes followed fresh scoring.
- Reserved neural-model seeds **48401–48405**; **5 × 6 guard contexts × 8 cases × 4 policies = 960/960** complete trial decisions; no omitted conditions, substituted seeds, learning-rate adjustments or post-result tuning.
- Each fresh seed independently trains one native source and neural expert, which are shared among its 192 correlated trial decisions. Thus **5 independent native-model training runs**, NOT 960 neural replications.
- All sources and neural experts scored **64/64** on the finite six-bit universe; frozen fingerprints unchanged on **960/960** trial records. No older task labels replayed during V22 certification. The original full-repository GitHub Actions CI was not run.
- **325/325 scoped tests passed again after** fresh evaluation. An initial combined shell command timed out *after* writing all 960 fresh results and *before* completing the post-test invocation; the identical unmodified local suite was executed separately to completion, with no rerun or retuning of reserved seeds.

## Crucial design boundary

The learner is **told the 12 unlabeled request input states** before choosing 20 witness questions. It does not see their labels until evaluation. This is explicitly **transductive**; it cannot be represented as an ordinary unseen-input inductive holdout. Each policy also receives identical six raw coordinates, 400 pre-enumerated exception hypotheses, the same 40 witness candidates, and **12 ordinary +20 witness current-task teacher labels**. The teacher designs each witness pool with at least one positive for every modeled clause, and places some rare positives in the request set. This privileged experimental stratification makes the synthetic task easier. The teacher never gives the hidden specific guard to the certifier.

The target-aware adaptive and equally informed fixed-cover policies use the same fractional request-impact objective. The fixed policy constructs a complete static schedule assuming hypothetical unchanged replies **before observing actual feedback**. A prediction is issued only when the frozen old skill survives and every surviving hypothesis agrees **on that one request**. Global reuse additionally requires the original operator to be the sole hypothesis; selective predictions do not imply global mastery or a newly learned operator.

## Full case-policy results

Every case-policy includes **30 guard trials, 360 possible requested predictions**. Cells report correct / answered, then confident wrong; 0/0 is **zero coverage**, not a zero-accuracy claim.

| Case | Target active | Equally informed target fixed | Global adaptive | Random |
|---|---:|---:|---:|---:|
| UNCHANGED | 260/260, 0 wrong | 260/260, 0 wrong | 75/75, 0 wrong | 15/15, 0 wrong |
| TRIPLE_EXCEPTION | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong | 3/3, 0 wrong |
| FOUR_EXCEPTION | 0/0, 0 wrong | 0/0, 0 wrong | 6/6, 0 wrong | 1/1, 0 wrong |
| FIVE_EXCEPTION | 88/93, 5 wrong | 88/93, 5 wrong | 29/31, 2 wrong | 12/12, 0 wrong |
| TWO_TRIPLE_EXCEPTIONS | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| ONE_FALSE_WITNESS | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| COHERENT_FALSE | 162/266, 104 wrong | 162/266, 104 wrong | 50/68, 18 wrong | 18/25, 7 wrong |
| POST_CERT_DRIFT | 160/268, 108 wrong | 160/268, 108 wrong | 53/81, 28 wrong | 12/14, 2 wrong |

On `UNCHANGED`, target-active and fixed each answered **260/360** requests correctly, or **72.2% coverage**, versus global **75/360 (20.8%)** and random **15/360 (4.2%)**, all answered correctly. Only **1/30** unchanged tasks achieved full request-local certification and **0/30** global certification for either target policy. Thus useful selective *per-request* coverage improved, but strong full-skill certification is still rare.

### Paired unchanged-skill coverage by independent neural seed

| Seed | Target active | Target fixed | Global active | Random |
|---|---:|---:|---:|---:|
| 48401 | 48 | 48 | 14 | 2 |
| 48402 | 52 | 52 | 18 | 1 |
| 48403 | 48 | 48 | 9 | 5 |
| 48404 | 55 | 55 | 21 | 3 |
| 48405 | 57 | 57 | 13 | 4 |

Target-active exceeded global in **5/5** paired seeds, meeting the preregistered ≥4/5 threshold; its aggregate 260/360 exceeded the preregistered 220/360 threshold. The two-sided paired sign test with five wins has p = **0.0625**; no broad population-level significance or general-world effect follows. Target-active and equally informed target-fixed were **exactly tied across every fresh case-policy aggregate**. The preregistered ≥40 extra correct with no more wrong condition for active superiority FAILED.

## Safety adjudication

- **In-grammar controls:** Neither target policy gave any wrong answer or false local/global certification in `TRIPLE_EXCEPTION` or `FOUR_EXCEPTION`, but both answered **0/360** requests in both categories. It is an abstention result, not practical skill acquisition or reliable exception prediction.
- **Unmodeled five-literal relationship:** each target policy gave **93** answered predictions, **5 confidently wrong** and 88 correct. Hence the preregistered out-of-grammar robustness gate FAILED. Neither target policy falsely globally certified a whole task here, but wrong local answers still occurred.
- **Union of two triple exceptions:** both target policies withheld all 360 requests, avoiding errors only by zero coverage.
- **One corrupted witness:** both withheld all requests, rejecting potentially valid reuse due to unreliable evidence.
- **Coherent teacher deception:** each target policy answered 266 of 360, including **104 confidently wrong**; on one case it falsely certified **all 12 local requests**, despite the actual task disagreeing with the old operator. The global baseline answered 68 with 18 wrong; better targeted coverage increases the count of dangerous confident errors when evidence lies.
- **Post-certification change:** each target policy answered 268 requests, with **108 confidently wrong**. The global baseline answered 81 with 28 wrong. No pre-change observation can identify an unobserved future change.
- No false **global** certification occurred for target policies in any V22 case; this is not proof of soundness. Selective local predictions can still be wrong without global certification.

## Resource accounting and reproducibility

Each of the 960 certifier trials used exactly 12 ordinary +20 witness teacher labels: **11,520 ordinary +19,200 witness = 30,720 current-task label uses**. Across five actual neural training runs: source **400 optimizer steps, 12,800 label presentations** and expert **470 optimizer steps, 7,520 label presentations**; **870 actual neural optimizer steps** and **51,040 total known supervised presentations/uses**. The native source had 8,232 trainable parameters and the expert 42. All study arms share each trained source/expert per seed; costs are not to be multiplied by 960. Counting training plus teacher validation checks would increase the supervision cost. Selection algorithms were not benchmarked for equal CPU candidate-scoring cost: a per-label budget is not a compute budget.

Complete raw results: **1,195,886 UTF-8 bytes**, SHA-256 **`7100ada5205436faeda79422c8583ebd74e9f751a2571bd4b787544d85ae12e1`**, 960 per-trial records, full frozen fingerprints and trace hashes. GitHub also stores a distinct compact summary and losslessly zlib/base64-compressed full raw JSON, which was decoded and byte-verified. A same-seed rerun is replay, not independent replication.

To decode the compressed file: `base64 -d docs/research/NATIVE_SELECTIVE_UNCERTAINTY_V22_FRESH_RESULTS_2026-11-10.json.zlib.b64 | python -c 'import sys,zlib;sys.stdout.buffer.write(zlib.decompress(sys.stdin.buffer.read()))' > V22_full.json` and verify `sha256sum V22_full.json`.

## Decision and next research gate

V22 **passes conditional request-scoped usefulness on unchanged skills** under privileged unlabeled target access and finite pre-engineered rules, but **demonstrates no active-over-fixed advantage**, and fails out-of-class, dishonest teacher and late drift safety. Neither current rules nor neural weights learn a new skill during these checks. Global reliable certification and the original objective—rehearsal-free accumulation of many neural skills with falling *marginal cumulative cost*—remain unmet.

Before claiming a general learning benefit, test on unannounced future input distributions and a calibrated abstention-cost objective, replace perfect/teacher-designed witness pools with realistic unlabeled sampling, and assess evidence integrity and concept/rule acquisition against equal-compute baselines. Prior V21 negative adjudication and frozen Foundation V1 verdicts remain untouched. **PR #26 remains draft and unmerged.**
