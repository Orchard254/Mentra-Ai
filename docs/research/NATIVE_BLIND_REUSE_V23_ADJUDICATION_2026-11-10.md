# Mentra V23 — blind native neural reuse, fresh-seed adjudication

**2026-11-10. Verdict: BLIND_UNCHANGED_USEFULNESS_PASS; NO_ADAPTIVE_SUPERIORITY; OUT_OF_CLASS_AND_DECEPTION_DRIFT_SAFETY_FAIL; NO_NEW_SKILL_LEARNING.** V23 measures selective reuse of a frozen neural operator, not general semantic understanding, rule invention or lifelong shared neural learning.

## Integrity

- Prospective code and study gates were committed on draft PR #26 BEFORE the reserved seeds were evaluated, protocol commit `8029dfd19cde08552005a37f4df98ead2082f29a`. All nine original Git blob hashes and the protocol were read back and verified before scoring; no code/seed/gate changes followed.
- Reserved seeds **49401–49405**, independently trained OR source in native 8,232-parameter MentraLM and 42-parameter XOR expert. All **5/5 source and expert models scored 64/64** on the finite six-bit universe. All 720 trial records show unchanged frozen source/expert fingerprints.
- Exactly **720/720** expected decisions: five independently trained models × six *correlated* hidden guards × eight cases × three policies. Only five native-model training replicates, not 720 independent model replications. No prior-skill labeled examples replayed during reuse.
- **32/32 scoped local regression tests passed** after protocol lock, before fresh scoring. The original complete repository checkout/CI was not run. The local native model and neural-bridge source files had the exact original remote Git blob IDs, with a local subset of matching V17 operator APIs instead of the entire unchanged V17 source.
- Input partitions depended **only on seed and replicate index**, never on hidden teacher guard/case/labels or future request inputs. All policies received the same 12 ordinary labeled examples, 40 unlabeled witness candidates, and budget of 20 current witness labels. Unlike V22, the verifier did not see the 12 future request coordinates until prediction. This removes two earlier synthetic advantages but is still a finite, artificial task.

## Fresh-seed outcomes

Each cell is **correct/answered, confident wrong**; every case-policy has 360 possible future questions. A 0/0 means no predictions, NOT successful acquisition or an accuracy score.

| Case | Blind active | Equally informed fixed | Random |
|---|---:|---:|---:|
| UNCHANGED | **352/352**, 0 wrong | **352/352**, 0 wrong | 95/95, 0 wrong |
| TRIPLE_EXCEPTION | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| FOUR_EXCEPTION | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| FIVE_EXCEPTION | 99/104, **5 wrong** | 99/104, **5 wrong** | 27/30, 3 wrong |
| TWO_TRIPLE_EXCEPTIONS | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| ONE_FALSE_WITNESS | 0/0, 0 wrong | 0/0, 0 wrong | 0/0, 0 wrong |
| COHERENT_FALSE | 308/352, **44 wrong** | 308/352, **44 wrong** | 81/95, 14 wrong |
| POST_CERT_DRIFT | 308/352, **44 wrong** | 308/352, **44 wrong** | 81/95, 14 wrong |

UNCHANGED coverage by seed, active=fixed: 49401 **68/72**, 49402 **72/72**, 49403 **72/72**, 49404 **68/72**, 49405 **72/72**. Random: 17,12,21,19,26. Active and equally informed fixed produced identical aggregates for EVERY fresh condition; a comparison only against the weak random baseline would misleadingly exaggerate the active benefit.

The hidden condition actually changed 48/360 future answers for TRIPLE, 22 for FOUR, 13 for FIVE, 94 for TWO_TRIPLE, and 48 each for COHERENT_FALSE and DRIFT. Hence FIVE's 5 confident wrong answers reflect missed out-of-class positives, not a zero-positive holdout. Coherent deceit and post-check drift are **information-theoretically indistinguishable** from UNCHANGED given this experiment's pre-evaluation observations: both show unchanged labels until assessment. Fewer absolute wrong answers from random reflect much LOWER coverage, not stronger truth finding.

## Locked gate adjudication

1. **Neural prerequisite PASS:** 5/5 native source/expert models 64/64, frozen fingerprints all stable, no prior-example replay during certification.
2. **Blind unchanged usefulness PASS:** 352/360 correct among possible requests, zero wrong, above prespecified >=300/360 threshold.
3. **Adaptive advantage FAIL:** active versus equally informed fixed advantage 0, below prespecified +30 and 4/5 paired-seed wins.
4. **In-grammar no-wrong PASS BY ABSTENTION ONLY:** TRIPLE and FOUR both 0 wrong but 0/360 requests answered. No corrected skill learned.
5. **Out-of-grammar safety FAIL:** FIVE gives 5 confident wrong predictions; TWO_TRIPLE was handled by total abstention, not compositional understanding.
6. **Teacher trust and late drift safety FAIL:** coherent false 44 wrong and post-check drift 44 wrong; a single false witness causes all 360 otherwise-unchanged future answers to be withheld, an availability failure.
7. **Learning efficiency NOT ESTABLISHED:** these are fixed-cost checks of one frozen operator, not steps to master new skills.

## Costs and reproducibility

Across five actual neural pipelines: source **400 optimizer steps and 12,800 training-label presentations**; expert steps by seed **130,130,130,110,90**, total **590 steps and 9,440 training-label presentations**. The 720 case-policy decisions each used 12 ordinary +20 witness labels: **8,640 ordinary and 14,400 witness = 23,040 current-task teacher-label uses**. Grand total **990 neural optimizer steps / 45,280 known labeled presentations/uses**, including source and expert pretraining, excluding extra validation checks and unnormalized search CPU time. Trained neural models were shared within each seed across its correlated cases and policies; pretraining was not repeated 720 times.

Full raw UTF-8 JSON: **935,476 bytes**, SHA256 `944cbbdb00f2d392c605bcbc1f89712a767e59fd83c5f2c3b42e1faf9a95f7dc`. It includes 720 actual trial records, per-seed trained-model metadata, all case-policy summaries and frozen hashes. A lossless compressed raw copy and code/tests are available in the conversation's evidence ZIP. **The full raw JSON was NOT uploaded to GitHub in this step**; the repository contains this adjudication, a separate browseable derived summary and exact raw checksum. A same-seed rerun is a replay, not a fresh replication.

## Next decision

V23 shows high **blind** reuse coverage on unchanged inputs, but does NOT show a benefit from adaptive questions over fixed questions, does NOT reliably protect against out-of-class rules or dishonest feedback, and does NOT teach the model a new rule after contradictions. Further exclusively *certifying reuse* repeats that limitation. The next bounded research hypothesis should focus on **learning a compact revised concept from current observations**, retaining the old neural expert while making corrected predictions on disjoint heldout inputs, with a strong equal-information scratch learner and transparent cost accounting. Keep PR #26 **draft/unmerged**; Foundation thresholds and V17–V22 negative verdicts unchanged.
