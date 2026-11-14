# E116 Task Contract — Genuine Old Error Learning

- **Owner authorization:** “Experiment”, continuing E115 proposal to train correction/help selection from genuine E109 failures.
- **Question:** Can a newly trained gate identify true native greedy E109 mistakes, choose when to request another frozen skill, and repair previously failed words without changing any prior weight?
- **Frozen parents:** exact E106 surrogate + E108 Stage-A POS + E109 reversal + E110 router + E111 cloze + E112 familiar-word memory, 149,039 ancestral params; proof via pre/post model state fingerprints and old outputs.
- **New params:** 2,177 per E116 MLP detector; no new E112 vocabulary and no old weight optimizer updates.
- **Data:** offline cmudict words, lengths 4–12, 112,796 scanned; exclude all prior-exposed words and historic repairs, 108,804 remain; true E109 greedy errors only. No injected edits.
- **Split:** SHA256 prefix-4 word family (60/20/20) fixed before training. 197 actual model-word errors in train, 92 dev, 85 test. Three trained seeds, same word sets across source models.
- **Teacher:** compares normal E109 prediction with genuine source word to label correctness. Labels are NOT available to runtime detector or E112 candidate proposer.
- **Threshold:** train MLP on balanced-ish subsample (197 errors, 6,895 correct), 250 AdamW updates; choose on dev at ≤0.1% false-positive budget; no test tuning.
- **Baselines:** E109 confidence minimum, second-position confidence, word initial repeat, classical weighted logistic (post-hoc stronger control), earlier E113 fixed gate, plain exact string reverse.
- **Success conditions:** demonstrably identify actual unseen-word E109 mistakes better than simple low-confidence threshold; old weights unchanged; do not overcorrect. For autonomous repair, require new errors corrected with none harmed and beat software/linear controls.
- **Verdict:** detection improved (80–81/85 true positives) but logistic beat neural (85/85), and E112 supplied no repairs on the 65,880 heldout cases. Two known historical errors fixed with frozen E112; insufficient for broad repair/generalization claim.
- **Integrity:** local 12 focused tests, full raw cached features with SHA files, checkpoint fingerprints and extracted ZIP verification. No paid compute, no GitHub Actions verification.
- **Status:** draft, not merged or official Academy accepted.