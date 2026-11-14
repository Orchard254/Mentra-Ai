# Mentra E117 — Source-grounded neural correction for unfamiliar words

**Status: Research only; do not merge or promote.** This is a continuation of E106's **surrogate**, not the original unavailable E105 or an accepted Mentra Academy single-student checkpoint.

## Experiment question

After E116 learns to detect *real* errors in E109's frozen REVERSE head, can we train a **separate new neural correction generator** to recover unseen words that E112's **114-word memory bank** cannot supply, without changing a single earlier learned weight?

**Yes for these source-grounded reversible spellings, but not a general answer-repair mechanism.** The original complete reversed input already contains every correct letter. A simple `input[::-1]` solves this task with **100% accuracy** and no training. This neural study tests frozen-skill composition and value of learning from genuine errors *within* that trivial deterministic task.

## Training and frozen lineage

- Exact ancestors: E106 word source and recognizer → E108 Stage-A POS → E109 reversed-word pointer → E110 COPY/REVERSE instruction router → E111 missing-word cloze → E112 familiar-word mask memory → E116 genuine-error detector. Earlier E114/E115 gates are **not used at inference**.
- **149,039** ancestor parameters plus the selected **2,177-parameter E116 detector** remain unchanged. One **2,736-parameter** new E117 `ReversalPointer` candidate head is trained per source seed; **3** saved new heads.
- Uses E116's frozen 108,804 real-word dictionary snapshot, prior-exposure exclusions, and first-four-letter SHA256 family partition. 65,880 heldout model–word cases contain **85 naturally occurring E109 errors**. No artificially corrupted E109 outputs are used as E117 training error examples.
- The union of actual E109 train-split mistakes is **176 distinct word forms** (197 model–word errors). Each run trains on these plus 1,010 other word forms, totalling **1,186** labeled `reversed input → correct output` pairs. 267 development words, never test identities. **325** local Adam updates per parent seed, selecting checkpoint on development only.
- Architecture provides a **trainable attention/pointer that copies characters from its original input**. No explicit gold source-position labels are given. This is not discovery of arbitrary reversible rules.
- For a final answer, frozen E116 requests help, the new head supplies a candidate, and a deterministic check requires `candidate[::-1] == input`. This verifier means any accepted suggestion is **already proven correct** for this exact-string reversal task; it would not apply as-is to sentence completion or unknown word spelling.

## Measured heldout results

| Method | Correct / 65,880 model–word cases |
|---|---:|
| Original E109 head | 65,795 |
| New E117 candidate only, no gate | **65,874** |
| E116 detector + E117 candidate + strict source verifier | **65,875–65,876** depending detector seed |
| Direct Python reversal | **65,880** |

The new candidate generated the correct word on **all 85** true E109 heldout errors, but independently made **6 mistakes** on examples E109 had handled correctly. The E116 detector flagged 80–81/85 errors, plus some correct answers. The strict source verifier refused unproven suggestions, giving **80–81 genuine repairs, zero broken answers**.

**Ablation:** train the same new architecture on the same number of training words, replacing the 176 real E109 error word forms with 176 other correctly handled training words. This head correctly generated **72/85** true E109 errors (vs failure-focused **85/85**). But the full exam shows high initialization dependence: the ablation scored 21,689 / 21,960 in seed1301 and **21,960 / 21,960** in both other seeds. That makes the evidence of a general *failure-practice advantage* preliminary, not definitive.

**900 disjoint, generated nonce strings per seed:** old E109 **2,652/2,700**, failure-focused E117 **2,696/2,700**, same-size no-hard-error ablation **2,672/2,700**, direct reversal **2,700/2,700**. Same 900 nonce word forms tested on all three seed lineages; do not treat the 2,700 as unique words.

Historical cases: `noitarepsaxe` is fixed from `eaasperation` to `exasperation`; `ylevisnepxe` from `eepensively` to `expensively`. These were seen in earlier investigations and are **regressions**, not a sealed blind exam. `COPY noitarepsaxe` remains `noitarepsaxe`.

## Run

Requires Python 3.13, PyTorch 2.10 CPU, NumPy, cmudict, scikit-learn, pytest, and **exact bundled ancestral checkpoint directories** at the same level as `mentra_e117`. Extract the provided ZIP and from its root:

```bash
cd mentra_e117
python -m pytest -q test_e117_repair.py
python e117_predict.py noitarepsaxe --parent-seed 1302 --gate-seed 1301
python e117_predict.py ylevisnepxe --parent-seed 1303 --gate-seed 1301
python e117_predict.py noitarepsaxe --instruction COPY
```

Repeat training, ablations, and evaluation (CPU only):

```bash
python e117_open_vocabulary_repair.py --steps 325
python e117_ablation.py
python e117_nonce_ablation.py
python e117_full_raw.py
```

`results/summary.json` includes **all changed heldout cases** for the three gate seeds. See `RESEARCH_REPORT.md` and `TASK.md` for additional limitations. No full-repo GitHub Actions checks were run, and no official Academy model or main branch was modified.