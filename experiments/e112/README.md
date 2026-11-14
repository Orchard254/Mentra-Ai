# Mentra E112 — frozen-parent missing letters (research, negative OOV transfer)

**Owner instruction:** Teach completion of 1, 2 or 3 missing letters, emphasizing words Mentra failed in previous experiments, and examine words both familiar and unfamiliar to its saved earlier models.

## How it learns

A two-column teacher provides `masked_word, original_word` pairs. Example: `p_ncil,pencil`, `bl__ket,blanket`, `exas___ation,exasperation`. Underscores mark the **exact missing positions**; spelling length is supplied, with visible letters copied unchanged. No sentence context or information about pronunciation or meaning is provided.

### Two explicitly different neural tasks

1. **Familiar memory head**: train a 114-class word-ID network on known words, including 14 priority words selected from earlier saved failures. The word targets are the 114 original spellings. Previous checkpoints remain frozen. Held-out *mask patterns* for these same word identities are excluded from training. This measures recall under missing letters, **not new-vocabulary transfer**. 30,466 new parameters.
2. **Open-vocabulary letter head**: teach a 27,306-parameter bidirectional char denoiser on the same familiar words plus **900 other training words**; only masked positions contribute cross-entropy loss, and known letters are copied unchanged. **270 different real words**, all excluded from the earlier studies, are withheld by word identity; also evaluate 270 synthetic random nonce words. 126 separate development word types, never use test answers to train. Exact words on 1/2/3 held-out masks are compared with the target, including errors.

Both heads consume a frozen alphabet embedding inherited from **E106**. The entire E111 experimental chain—E106 word encoder/recognizer, E108 POS, E109 reversal, E110 router, E111 cloze—has **118,573 frozen parameters** and is checked by state hashes and unchanged old outputs. There is **no access to the original E105 checkpoint** and no accepted Mentra Academy student checkpoint.

## What happened? Three CPU seeds

| Exam (same words scored across three runs) | Correct / total | Accuracy |
|---|---:|---:|
| Familiar word-ID head; reserved 1/2/3-hole patterns | **974 / 1,026** | **94.9%** |
| Previous-failure words; reserved patterns | **126 / 126** | **100%** |
| Simple train-bank wildcard dictionary baseline (familiar) | **978 / 1,026** | **95.3%** |
| Character head on previously unseen real word types | **208 / 2,430** | **8.6%** |
| Same architecture, random frozen char embeddings (unseen real words) | **200 / 2,430** | **8.2%** |
| Character head on random nonce spellings | **37 / 2,430** | **1.5%** |

The *same 114 familiar identities*, *same 14 hard identities*, *same 270 unfamiliar test identities* and their same fixed masked spellings recur across three different parent/head seeds. The counts are multiple model judgments, not independent words.

The original frozen E106 recognizer (no E112) already handled 321/330 single-letter deletions on its 110 originally known words, but 75/330 with 2 missing and 66/330 with 3 missing. The new memory head improves across multiple holes, but it is still slightly worse than a standard wildcard lookup over the same familiar-word bank.

**Scientific verdict:** positive familiar closed-vocabulary recovery, **no convincing open-vocabulary generalization** and no meaningful evidence the earlier frozen embeddings caused improvement (random-embedding control nearly identical). When letters are absent in a word never observed before, the true spelling is often underdetermined—e.g., `c_t` can be *cat*, *cot*, or *cut*. Additional context or additional lexical information is required.

## Reproduction (CPU, no keys)

From the extracted archive **root**, which contains `mentra_e106/`, `mentra_e108/`, `mentra_e109/`, `mentra_e110/`, `mentra_e111/`, and `mentra_e112/`:

```bash
cd mentra_e112
python -m pytest test_e112_missing_letters.py -q
python e112_predict.py bl_nket p_ncil exasp_ra_ion
python e112_predict.py zzzz___ --mode novel
python e112_missing_letters.py --seed 1301 --steps 700
python e112_memory.py --seed 1301 --steps 500
python e112_control.py --seed 1301 --steps 700
python e112_prior_baseline.py --seed 1301
python e112_aggregate.py
```

The training commands rerun the experimental candidate training and **overwrite only E112 candidate output files** in the extracted copy; prior checkpoints remain read-only. Run with `python -m pip install torch scikit-learn cmudict pytest` if dependencies are not present. No paid GPU, remote service, or external model is used.

`e112_predict.py --mode auto` has an explicit **nonlearned** routing rule: if the masked spelling matches the 114-word known bank, try the memory head, otherwise use the character head. This is a demonstration only and cannot be described as a learned general router. A familiar candidate can accidentally match a truly unfamiliar input.

## Research evidence constraints

- Missing positions and original length supplied; there is no ambiguity about *where* the missing characters belong, only *what* they are.
- The "historical failure" words were misclassified or reverse-transcribed earlier; that is not historical evidence they previously failed missing-letter recovery.
- Train, dev, and new-word exam word identities are disjoint and novel exam words are excluded from E106/E109/E110/E111 exposure, but the full experiment was developed with intermediate results inspected, **not sealed** by an independent examiner.
- No new multi-skill formal Academy checkpoint is promoted; the E111 cloze task was itself a negative result. Do not merge experimental stacked PRs into main on these findings alone.
- For reproducibility audit all individual checkpoint, training, failure and control files under `results/` plus `summary.json` and the archive checksum manifest.