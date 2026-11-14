# Mentra E113 — direct evidence of bounded cross-skill reuse, not new neural learning

**Status: research-only developmental improvement; no Academy promotion.** 2026-11-14. The E113 procedure performs **zero optimizer updates, adds zero trained parameters, and leaves all prior weights frozen**. It is an integration of trained E109 and E112 components, not a new trained seventh skill. All checkpoints derive from the **E106 surrogate lineage**, not the unavailable actual E105 checkpoints or an accepted single Academy student.

## Hypothesis and intervention

E109 reverses a supplied character sequence with a learned, position-aware copy-attention head. E112 has learned to identify 114 known words from masked spellings. When E109 produces a possibly wrong word, E113 searches by masking one uncertain output position and asks the **frozen neural E112 memory head** for a corrected word. The correct answer is never supplied to the E113 inference procedure; only the reversed input and model outputs are available.

To avoid correcting ordinary valid words to similar memorized words, E113 accepts only unique candidates matching every unmasked character with E112 memory probability ≥0.90 and the original E109 output-character probability <0.75 at the proposed change position. Already-exact stored words are left alone. These thresholds and the search/gating procedure are **hand-designed**, not learned. The 0.75 threshold was **retrospectively chosen after examining false corrections**, so the old-test improvement is development evidence, not a sealed independent success.

## What happened — actual three-seed evaluations

| Same saved test cases | Original E109 correct | E113 combined correct | Net gain |
|---|---:|---:|---:|
| E109 real-word heldout set (three × 135) | 403/405 | **405/405** | +2 |
| E109 nonce-string heldout set (three × 135) | 393/405 | 393/405 | 0 |
| First E113 fresh word set (270 types × three seeds) | 807/810 | 807/810 | 0 |
| Separate *post-threshold* fresh set (270 disjoint types × three seeds) | 809/810 | 809/810 | 0 |

The two recovered real-word failures were:

- Seed 1302: input `noitarepsaxe` → prior `eaasperation`, combined `exasperation`; E109 erroneous character confidence 0.527 and E112 proposed word confidence 0.9998.
- Seed 1303: input `ylevisnepxe` → prior `eepensively`, combined `expensively`; E109 erroneous character confidence 0.671 and E112 proposed word confidence 0.9997.

**Failed first-pass policy is preserved in evidence.** Without the E109 uncertainty gate, the neural memory changed an already correct `seamon` to `season` (on an E109 test) and `laughter` to `daughter` on the first fresh word set (three runs). Before the gate, 404/405 E109 real test cases and 804/810 fresh cases were correct. The refined gate rejects these changes. The gate was not preregistered, and the additional confirmation set did not contain any E112 memory-triggered correction. It therefore only checks abstention on the new set, not novel error-repair efficacy.

## Controls, limits and failure modes

- **Unique one-substitution dictionary lookup over the same 114-word bank**, using the same E109 confidence gate, matched the neural-corrected accuracy on all evaluated sets. The method is **not superior to simple matching**.
- Shuffling the association between E112 learned memory output IDs and word spellings prevented both historical repairs, showing the actual trained label associations are used, but this does not establish advantage over a dictionary.
- Trivial deterministic Python string reversal scores 100% on all these input-to-output reversal tasks and needs **no** neural learning. This is an educational reuse demonstration, not a better reversing algorithm.
- The 14 E112 priority words explicitly included `exasperation` and `expensively`, because they had failed E109. Thus, the recovery target words were part of the E112 memory-training bank; it is **not evidence of recovery of unseen word identities**.
- The 270 new confirmation word types are word-disjoint from the first 270 fresh types and from prior E106–E112 exposures by deterministic construction, but reused across all three model seeds: **810 judgments, 270 unique word types**. Thresholds were developed in the same session; this is not an independently prepared sealed exam.
- No E108 noun/verb or E111 sentence-cloze failures were repaired. Their components were frozen; E113 changes only the composed REVERSE command output path.

## Frozen model lineage and tests

The six earlier loaded neural modules contain **118,573 frozen parameters**, and the E112 familiar-word memory head contains **30,466 frozen parameters**; **149,039 read-only parameters are loaded**, with zero new parameters. The separate E112 novel-character head is not loaded; it remains unmodified on disk. Parent state-dict SHA-256 hashes and previous predictions are compared pre/post. E110's COPY command remains unchanged, while REVERSE can now use the recovery path.

- Python 3.13.5, PyTorch 2.10.0 CPU, offline `cmudict`, `pytest`; no GPU, paid API, or external teacher.
- `python -m pytest -q test_e113_cross_skill.py` → **8 focused tests passed** locally.
- Reproducibility files: `report.json` (first pass, ungated errors, gated outcomes, label-ablation), `confirmation.json` (second fresh set), `e113_cross_skill_repair.py` (expensive full exploration), `e113_confirmation.py` (efficient gated confirmation), `e113_predict.py` (read-only interactive demo), and `test_e113_cross_skill.py`.
- Full E113 ZIP bundles exact original E112 parent archive contents and preserves the original E112 SHA256 evidence manifest, with a new E113 SHA256 manifest for the entire inherited bundle and added files. Binary checkpoints are deliberately excluded from the GitHub patch.
- Full Mentra repo CI and hosted GitHub Actions are unverified due to account limits. **Do not merge or promote this research draft.**

**Conclusion:** The first directly demonstrated cross-skill repair of two historical reversal failures using already trained word-memory weights, with previously learned components still frozen. It is a limited, hand-routed, closed-bank correction; the scientific question of general reusable learning remains open.