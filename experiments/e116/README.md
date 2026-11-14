# Mentra E116 — Learn to detect *genuine* previous mistakes (research)

**Status:** Research-only; **not** an official Mentra Academy checkpoint; do not merge/promote this draft.

## Purpose and key distinction

E114/E115 trained help policies mostly on **artificial, deliberately induced** E109 spelling errors. E116 instead supervises a new error detector using mistakes that the real, frozen E109 reversal model made under its normal, greedy predictions. The model learns to **request help**, not to independently generate an unknown correct spelling.

**No earlier weights are changed.** Frozen checkpoint lineage: E106 source/recognizer → E108 noun/verb → E109 reversal → E110 COPY/REVERSE router → E111 missing-word head → E112 familiar missing-letter memory. This is the **E106 surrogate**, *not* the original missing E105 checkpoint or Academy student.

## Measured outcomes

The initial exploratory cmudict scan covered 112,796 unique ASCII word forms (lengths 4–12). Real E109 mistakes: 129, 79, and 189 for seeds 1301, 1302, 1303. After excluding all previously exposed word forms and the two historical E113 errors, **108,804 distinct words** remained; there were **374 genuine errors across three source seeds**.

Deterministic word-family split uses SHA-256 of the **first four letters** so related prefixes do not enter both training and tests:

| Split | Model-word cases | Actual natural errors |
|---|---:|---:|
| Train | 193,740 | 197 |
| Development | 66,792 | 92 |
| Test | 65,880 | 85 |

Three new, independently initialized **2,177-parameter** MLP detectors trained on the **same** 197 true error cases + 6,895 sampled correct examples. Thresholds selected only on development at ≤0.1% *development* false-alarm rate; no hyperparameter selection on the test set.

| Detector | True test errors found / 85 | False alarms on 65,795 correct test outputs |
|---|---:|---:|
| MLP 1301 | 81 | 105 |
| MLP 1302 | 81 | 99 |
| MLP 1303 | 80 | 107 |
| Low-confidence baseline | 26 | 131 |
| **Classical logistic regression** (post-hoc comparator) | **85** | **81** |

**The classical linear baseline performed better than all three neural gates.** The score is error *detection*, not repair accuracy. The thresholds met the false-alarm constraint on development, but actual heldout FPR drifted to 0.12–0.20% across detectors, and to roughly 1–2% on invented words.

The two genuine historical reversal errors, excluded from gate supervision, were detected and **corrected using the frozen E112 familiar-word head**:

- E109 seed1302: `noitarepsaxe → eaasperation` → **exasperation**
- E109 seed1303: `ylevisnepxe → eepensively` → **expensively**

The four already-correct historical predictions remained correct. **Caveat:** these two words were deliberately taught to E112 and already examined in E113–E115, so this is retrospective regression, not independent proof of unknown-word correction.

On **all 65,880 heldout model-word predictions**, the E112 114-word memory bank supplied **zero** valid correction suggestions to the E116 help requests. **Zero new mistakes were repaired and zero correct answers were damaged.** Detection has transferred to new word forms, but the correction skill has not.

## How to run

Requires Python 3.13+, PyTorch 2.10 CPU, NumPy, scikit-learn, cmudict, pytest and the exact saved ancestral checkpoints. The download contains all required parents, the 108,804-word snapshot, genuine-error data caches and the three trained E116 gates.

```bash
cd mentra_e116
python -m pytest -q test_e116_genuine_failures.py
python e116_predict.py noitarepsaxe --parent-seed 1302 --gate-seed 1301
python e116_predict.py ylevisnepxe --parent-seed 1303 --gate-seed 1302
```

To repeat training completely from the saved genuine-error feature tables:

```bash
python e116_run_cached.py --steps 250
python e116_controls.py
python e116_logistic_historical.py
python e116_end_to_end.py
```

To recalculate the actual E109 greedy outputs instead of trusting the 3 saved `.npz` tables (uses the included dictionary word snapshot and parent checkpoints):

```bash
python collect_seed.py 1301
python collect_seed.py 1302
python collect_seed.py 1303
```

The `.npz` labels are **true old greedy correctness**, never injected single-token mistakes. `e116_predict.py` does not receive an expected answer or teacher label.

## Scientific limitations

1. The model is the research **E106 surrogate** lineage; no original E105 official weights or Academy promotion.
2. The author inspected aggregate real-error counts before choosing the protocol. The test partition was fixed before training, but not externally blinded/sealed.
3. The three gates share train/dev/test word identities, so results are repeated models, not independent word samples.
4. Some shared word morphology remains despite grouping by first four letters; no rigorous lemma-based split.
5. A plain logistic classifier wins. A Python string reversal is still **exactly 100% correct** without machine learning.
6. False-alarm rates grow for novel invented words. **Do not blindly replace answers** merely because an error detector flags them.
7. All ancestor research PRs are draft/unmerged, GitHub Actions not verified due to account credit limitations.

See `RESEARCH_REPORT.md`, `results/summary.json`, `results/controls.json`, and `results/end_to_end.json` for full counts and provenance. Binary checkpoint files stay in the user archive, not in GitHub.