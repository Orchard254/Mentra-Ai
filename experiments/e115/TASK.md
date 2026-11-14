# E115 research contract — feedback learning on frozen cross-skill help

**Owner request:** "Experiment" after E114's safe but overcautious learned gate. Experiment with learning from both correct and harmful corrections without changing older skills.

## Frozen continuation

- Real saved E106 surrogate through E114 experimental lineages, three seeds 1301–1303.
- Preserve all 149,039 parent weights, recognition/POS/reverse/COPY-REVERSE/cloze/masked-memory outputs. Check SHA256 fingerprints and snapshot outputs before/after.
- New optimizer touches only a fresh gate. No merge or Academy promotion.

## Teaching examples

- Use deterministic E114 word-identity-disjoint *gate training* 64 stored + 290 unfamiliar words. A mixture of genuine greedy E109 outputs and **deliberately corrupted** one-character sample outputs from the E109 probability distribution.
- Positive feedback: candidate repair exactly recovers the known original word. Negative feedback: a proposed correction changes a previously correct answer, or does not recover the right word.
- Candidate generation by frozen E112 memory NEVER reads gold; verified labels are used only by training and scoring.
- Original E112 has already learned all 114 stored words, including E115 gate test identities; do not claim E112 new lexical generalization.

## Two preregistered-to-local-run designs and evaluation

1. Two-stage learned request/accept MLP (1,922 params), 400 update steps, harm-weighted feedback.
2. Direct candidate acceptance MLP (401 params), 400 update steps, harm-weighted feedback.
3. Choose confidence thresholds ONLY on the same E114 development partitions, not any E114 test/confirmation. Evaluate each independently against do nothing, E113 fixed gate, E114 learned gate.
4. Replicate seed1301/1302/1303 and preserve both models, including negative results.
5. Perform an additional **new-word confirmation** with 270 fresh real words + 80 fresh one-letter near-bank real words, none in any previous E114 gate partition, after saving models and thresholds.
6. Separately report genuine unperturbed E109 greedy failures vs manufactured probabilistic errors.
7. Rerun hashes/test suite in a clean extracted copy; hosted CI unavailable due to depleted credits.

## Decision gate

Do not graduate unless (a) genuine historical repairs improve; (b) previously correct outputs remain safe on the disjoint OOV exam; (c) at least meets E113 baseline on useful corrections; (d) stronger than simple lexicon or algorithmic reversal. A partial improvement against E114 alone does not establish autonomous self-repair or solving catastrophic forgetting.