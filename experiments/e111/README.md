# E111 — Mentra failure-targeted missing-word learning (experimental)

User-directed next lesson after E110. This is **not** an official Mentra Academy checkpoint and **not** the lost E105 checkpoint.

Actual saved E110/E109/E108/E106 surrogate lineages are restored. **All 76,705 parent parameters remain frozen.** Only new E111 word-completion heads learn.

## Task examples

| Sentence with one blank | Supervised word |
| --- | --- |
| `A thick [MASK] kept the baby warm.` | `blanket` |
| `The camera can [MASK] a clear image.` | `capture` |
| `Use a calculator to [MASK] the total.` | `calculate` |
| `The bird dropped a [MASK] from its wing.` | `feather` |

The word bank is always **12 specific previously difficult words**. At inference, the answer is restricted to one of those 12; there is **no free-form word generation or evidence of general language understanding**. The 12 source words come from auditable E107/E108 wrong-label records in `error_selection.json` and `historical_evidence/`.

## Run after extraction

From the archive root:

```bash
cd mentra_e111
python -m pytest -q test_e111_missing_word.py
python e111_predict.py 'The camera can [MASK] a clear image.' --seed 1301 --arm lexical_plus_frozen_e106
python e111_predict.py 'A soft [MASK] floated through the air.' --seed 1301 --arm lexical_plus_frozen_e106
python e111_missing_word.py --seed 1301 --steps 650 --output regenerated
python e111_context_controls.py
python BUILD_REPORT.py
```

Note: the saved main E111 seed 1301 recurrent checkpoint was trained with 650 steps (other two with 950). Rerunning seed 1301 with `--steps 650` produces its original checksum/fingerprint on this CPU/PyTorch setup. Commands may overwrite original controls if not using a separate working directory; for exact preservation, copy the tree first. Parent checkpoint hashes are always validated.

Dependencies: Python 3.10+, PyTorch, scikit-learn, pytest; CPU sufficient. No external pretrained model and no network required. The parent E110 package also carries earlier source code and model data; do not delete sibling folders.

## Local aggregate findings

| Approach | Original teaching sentences | New sentence templates | 
| --- | ---: | ---: |
| Frozen E106 vectors → new contextual bidirectional GRU | 288/288 (100%) | 23/144 (16.0%) |
| New neural lexical context head | 288/288 (100%) | 74/144 (51.4%) |
| Neural lexical + frozen E106 context head | 288/288 (100%) | 71/144 (49.3%) |
| TF-IDF word 1/2-gram logistic baseline | n/a | 29/48 (60.4%) |
| Constant single candidate from balanced bank | n/a | 4/48 (8.3%) |

Three runs **reuse the exact same 48 test prompts** (only model seeds differ). No suggestion of 144 independent sentences is intended. The test was inspected during local development; results are **developmental, not sealed independent confirmation**.

**Verdict: parent freezing succeeds, but missing-word competence fails.** A simple text overlap baseline outperforms each trained neural system. Need to learn grounded meanings and context relationships before a credible next stage. No accepted Academy skills advanced.