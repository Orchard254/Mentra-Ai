# E109 — Reversed spelling → correct spelling, with all earlier weights frozen

**Executed November 14, 2026. Draft research only. No promotion, no merge, no official Mentra weights changed.**

## Request and training contract

Teach reversed spelling recognition from word-level **input → target** pairs, e.g. `licnep → pencil`, `nedrag → garden`, while freezing the earlier lexical memory, spelling-recognition head and noun/verb model. Test **previously unseen real words** and **previously unseen synthetic letter strings** separately. Do not hide negative controls.

### Parents and their limitations

The three original local E106 surrogate source/word-recognizer pairs (seeds 1301, 1302, 1303), and the saved frozen E108 Stage-A noun/verb head (`split_17`) of each seed, were **loaded from genuine prior `.pt` checkpoint files**, not recreated by new training. E108's unsuccessful pseudo-label adapter was excluded. The separate E106 parent is not the true E105 learner, whose checkpoint files are still unavailable. This is therefore **not** the official single-student continuous-learning lineage specified by Mentra Academy's binding contract.

- Frozen parent: **68,879 parameters** (E106 lexical source + recognition classifier + E108 frozen POS Stage-A head).
- New E109 neural reversal head: **2,736 trainable parameters**, only new optimizer target, then frozen at conclusion.
- All source state fingerprints verified before and after. Outputs of 130 old recognition/POS probe words per run were **bit-identical**. No old parameters were updated or reset.
- Real learned neural weights saved as separate `.pt` per seed; every saved head reloaded with `weights_only=True`, strict state dict and a verified state hash. Full parent file hashes included in provenance.

## Teaching setup and data split

- `cmudict` Python package version **1.1.3** supplies permitted, locally installed English spellings; excludes original E106 vocabulary exposure outside the 110 already-known teaching words, plus E108 research-label pools.
- Every run used **560 training spellings**: 110 already-recognized E106 words and 450 additional unique real words (50 per length). Input = reversed text; label = correct text. No grammatical labels or target output-length/pointer-index supervision.
- Distinct **90 development words** (10 per length) selected for checkpoint selection, plus **135 new real words** (15 per length) and **135 brand-new synthetic nonce strings** (15 per length) held out from training and development.
- Word types are disjoint across these splits. Lengths **4–12** are present throughout. A model that learns position mappings restricted to these lengths has **not** demonstrated extrapolation to longer unknown lengths.
- Data selection seed varied (81109–81111), and parent-model seed varied (1301–1303). Thus count totals reflect three training trials, not 405 independent English word types.
- **325 Adam updates** per source seed; batch size 96; learning rate 0.008. Development accuracy examined every 25 steps; best development snapshot selected. Final set was not used for checkpoint selection.

### Explicit architectural assistance and source-label caution

The new head learns differentiable attention between source and target positions. The architecture **supplies a copy-pointer pathway** (output character equals a selected source character) and the input length. **The alignment weights are learned** from complete word outputs; *no position-index reversal labels* are used. The training script reverses source words to create input/target examples, but **inference contains no built-in `[::-1]` operation**. This is bounded supervised sequence-reordering competence, not discovery of unrestricted word meaning, formal verb/noun categories, or new vocabulary semantics.

## Reproduced results

| Exam | Seed 1301 | Seed 1302 | Seed 1303 | Total |
|---|---:|---:|---:|---:|
| Taught pairs | 560/560 | 560/560 | 560/560 | **1,680/1,680 (100%)** |
| Development words | 90/90 | 90/90 | 90/90 | **270/270 (100%)** |
| Heldout real words | 135/135 | 134/135 | 134/135 | **403/405 (99.51%)** |
| Heldout nonce strings | 131/135 | 132/135 | 130/135 | **393/405 (97.04%)** |

**Observed model outputs** (saved seed 1301 head):

| Reversed input | Predicted recovered word |
|---|---|
| `licnep` | `pencil` |
| `nedrag` | `garden` |
| `elppa` | `apple` |
| `etaluclac` | `calculate` |
| `noisiced` | `decision` |

**Failures preserved:** seed 1302 predicted `eaasperation` rather than `exasperation` from `noitarepsaxe`; seed 1303 predicted `eepensively` rather than `expensively` from `ylevisnepxe`. Some novel nonce words had repeated or substituted neighboring characters at length 11–12. Full per-word mistakes reside in `results/seed_*/report.json`.

### Baselines and controls

| Approach | Heldout real (405) | Heldout nonce (405) |
|---|---:|---:|
| E109 trained head with the frozen E106 character representations | **403 (99.5%)** | **393 (97.0%)** |
| Matched trained head with **random, frozen** character embeddings instead | 397 (98.0%) | 361 (89.1%) |
| Same head untrained (random weights) | 1 (0.25%) | Not evaluated |
| Deterministic Python string reversal | **405 (100%)** | **405 (100%)** |

The learned frozen E106 representations were associated with better E109 test results than random frozen representations in these three runs; that association does not prove an advantage in other task families, all-in training cost or general continual-learning efficiency. A deterministic string reversal remains a more accurate and simpler solution to this particular task. Comparisons across only three runs are not a population-level performance guarantee.

## Execution, evidence, and limitations

- Python 3.13.5, native `torch` 2.10.0+cpu, `cmudict` 1.1.3, pytest 9.0.2; no third-party paid model, network requests or GPU.
- `python -m pytest test_e109_reverse_recovery.py -q` → **8 passed** locally; includes actual gradient updates, freeze checks, tampered-parent failure, word splits, checkpoint exact reload and heldout accuracy checks.
- Fresh independent extraction/reproduction record is archived separately. GitHub Actions/full-repo CI **not run or verified** because credits are exhausted.
- Saved `.pt` head file ~15,925 bytes each. Existing E106/E108 frozen models remain the stored parent; no independent accepted Mentra Academy checkpoint changed.
- This experimental success should **not** be marketed as a new accepted F4 `REVERSE` competency; earlier required Academy foundations are unqualified, production new-lesson continuation API is missing, and source models are surrogate experimental branches.

## Next research choice

Preserve E109's head as a frozen candidate and test a new operation **without overwriting it**, preferably `REVERSE` versus `COPY` task selection under novel instructions and contradictory examples (input text alone is ambiguous). Evaluate transfer on unseen lengths/characters and previous identity/POS/reversal retention. A dedicated acceptance protocol is required before merge or graduation.