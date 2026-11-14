# E117 task contract — Genuine-error correction with frozen ancestry

- **Owner goal:** Continue Mentra experiment; recover unfamiliar words when E116 flags genuine E109 errors, not only 114 stored E112 memory words.
- **Input:** E109 REVERSE request on ASCII alphabetic words, length 4–12; earlier complete reversed input preserved.
- **Output:** Either existing frozen E109 result or source-verified correction from a separately trained E117 neural pointer.
- **Explicit algorithmic limitation:** original input is invertible, so direct reversal is perfect without a neural model; never describe E117 as autonomous language self-repair.
- **Train data:** E116 first-four-character family train split only, 176 distinct genuine error words plus 1,010 controls, no heldout word identities. Exact three saved E106/E108/E109/E110/E111/E112/E116 parent lineages. 325 optimizer updates, 3 parent seeds.
- **Frozen:** 149,039 original model parameters + E116 detector 2,177. No previous optimizer state resumed or earlier weights changed.
- **Trainable:** 2,736-parameter neural candidate head x3 seeds. Same-size ablation drops 176 error words, substitutes previously correctly handled training words.
- **Heldout:** 21,960 word types x3 source seeds = 65,880 model-word predictions, 85 native errors. Additional 900 fresh random non-dictionary nonce strings x3.
- **Controls:** exact direct reversal (perfect); original E109; ablation without genuine prior-error words; E116 detection-only; prior E112 memory (zero repairs on E116 exam).
- **Success criteria:** repair genuine E109 mistakes on withheld word identities, preserve previously correct outputs, check old-model fingerprints, compare with baselines and ablation. No Academy graduation claims.
- **Measured:** new raw candidate 65,874/65,880; integrated 65,875–65,876/65,880 (80–81 real corrections, zero damage); algorithm 65,880/65,880. Ablation 72/85 true-error candidate recall vs 85/85 focused; unstable across source seeds.
- **Review:** draft-only, independent challenge and full-repo CI missing. Scientifically this is a reversible-string task with a hand-coded correctness verifier, not a generally transferable verification rule.