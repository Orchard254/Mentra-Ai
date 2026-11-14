# Mentra E117 — Actual failure-targeted open-vocabulary correction

## Result

**Qualified within-task success, broad-generalization claim rejected.** The study makes a new, separate neural `REVERSE` candidate generator that can recover the actual spelling on **all 85 heldout genuinely wrong** E109 model–word outputs, unlike E112's fixed 114-word memory. The E116 neural detector flags **80–81** of them, yielding **80–81 actual repairs with zero damage** after a deterministic source verification check. The new raw generator also makes **six mistakes** on previously correct examples.

### Protocol

E116's exact word-family partition and original frozen model predictions are reused unchanged. E116 train/dev/test sets have 193,740 / 66,792 / 65,880 model-word cases. The new attention/copy pointer trains on **176 unique naturally failed train word types**, from 197 train model–word failures, plus 1,010 other train word types (**1,186 pairs**). Development **267** unique words including **87** unique previous-error words from the E116 dev split. No E116 heldout word identity or spelling family is used to optimize candidate weights. Three new pointer heads (**2,736 params** each) are attached to three source seed lineages. The E116 detector weights remain frozen. E117 selected checkpoints after **250–300** of **325** Adam steps based only on dev accuracy, achieving **267/267** dev words for each new head.

The E117 pointer is the same *architectural family* as E109 and supplied an explicit input-character copy bias. Neither is a discovered general string algorithm. The verification step tests exact `candidate[::-1] == reversed_input`. This requires the uncorrupted original input and a **manually supplied knowledge of reversal** and is a deterministic proof of answer correctness. Thus these results are principally about composing trained components without overwriting their ancestors.

### Genuine heldout error-correction counts

| Evaluation | E109 | New head (raw) | E116 gated and verified | Deterministic reverse |
|---|---:|---:|---:|---:|
| Parent1301, 21,960 | 21,930 | **21,959** | see detector pooled below | 21,960 |
| Parent1302, 21,960 | 21,943 | **21,958** | see detector pooled below | 21,960 |
| Parent1303, 21,960 | 21,922 | **21,957** | see detector pooled below | 21,960 |
| **Total, 65,880** | **65,795** | **65,874** | **65,875–65,876** | **65,880** |

New candidate raw output is correct on 30/30, 17/17, 38/38 original wrong answers (85/85). New head has **six entirely new errors** on correct old responses. The gated path never makes these six incorrect replacements because it demands exact source agreement.

| E116 gate seed | Requests | Correct E117 candidates on requests | Genuine errors repaired | Correct answers damaged | Total final correct |
|---|---:|---:|---:|---:|---:|
| 1301 | 186 | 186 | **81/85** | 0 | **65,876** |
| 1302 | 180 | 180 | **81/85** | 0 | **65,876** |
| 1303 | 187 | 187 | **80/85** | 0 | **65,875** |

Gate seeds evaluate **the same** 65,880 model-word cases, not three separate exam datasets. Old E116 gate models are unchanged; their alarm error and false-positive counts were previously reported in E116.

### Real error versus ordinary-word ablation

The same new pointer architecture, optimizer and word count were used, but the 176 train-split native E109 error word identities were replaced with 176 other *correctly handled* train-split words. Training/evaluation word identity partitions were unchanged.

| Parent seed | Failure-focused raw on native errors | No-hard-error control raw on native errors | Full heldout focused | Full heldout control |
|---|---:|---:|---:|---:|
| 1301 | **30/30** | 17/30 | **21,959** | 21,689 |
| 1302 | **17/17** | **17/17** | 21,958 | **21,960** |
| 1303 | **38/38** | **38/38** | 21,957 | **21,960** |
| **Total** | **85/85** | **72/85** | **65,874** | **65,609** |

The extra real-failure practice helped in one parent seed, but the equal-size control already attained perfection in two others. Seed dependence and the simple task limit the strength of this causal claim. No hypothesis testing over independent datasets performed.

### Completely new random letter strings (not dictionary words)

900 fixed generated nonce strings, each 4–12 letters, evaluated across all three parent seeds:

| Method | Correct / 2,700 |
|---|---:|
| Frozen E109 | 2,652 |
| Failure-focused E117 | **2,696** |
| Equal-size no-error training ablation | 2,672 |
| Deterministic exact reversal | **2,700** |

These are **900 distinct nonce word types x3 seed models**, not 2,700 unrelated strings.

### Historical earlier known mistakes

- `noitarepsaxe` → E109 `eaasperation` → E117 model `exasperation`; E116 requests help and the verifier accepts. 
- `ylevisnepxe` → E109 `eepensively` → E117 model `expensively`, same.
- `COPY noitarepsaxe` is unchanged. These historical words were seen by the researcher in E113–E116, not independently blinded; E117 does not claim they were never previously encountered across all ancestors.

### Preservation and reproducibility

- Exact prior frozen lineage: **149,039** E106/E108/E109/E110/E111/E112 parameters. E116's **2,177** gate parameters remain read-only. **2,736** new head parameters per source seed were actually optimized; only these new state files differ.
- Test suite verifies checkpoint hashes, nontrainable parent states, unchanged historical outputs, word-family split nonoverlap, native-error labels, correct/incorrect source-verification behavior and real optimizer updates.
- Archived data contains full E116 per-word feature tables and original parent checkpoints, source code and trained heads, exact study reports, ablation and nonce controls, and per-repair records.
- Original E105 word-ID checkpoint not available: **this is NOT the official Mentra Academy student**, no stage promoted. All research PRs are draft, no main changes.
- **Safety/scientific limitation:** the `candidate[::-1] == original_input` verifier is tantamount to a known correctness oracle for reversal. This cannot be generalized to other language tasks, and a one-line Python solution is safer and perfect. The new neural head is still an additional implementation of the same reversal operation, not a generalized spelling corrector.
- This is a local author-controlled exam with known E116 data and no externally sealed blind reviewer. Full-repo CI and GitHub Actions were not run/verified due to account credits. No paid compute.

**Next defensible experiment** is a non-invertible task where the answer cannot be reconstructed directly from the input, with verifier independent of gold answers: e.g. ambiguous missing letters using sentence context and multiple valid candidates, collecting genuine semantic failures and tracing skill-to-skill support. No claim of solved catastrophic forgetting until these gates are independently met.