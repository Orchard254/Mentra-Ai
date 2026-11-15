# R3 post-primary controls — frozen before execution

Original preregistered two-seed native training finished: 0/20 to 20/20 exact answers in each seed, from around 5.55 to 0.025 heldout answer loss. This used new entity names but the exact same four surface sentence constructions in training. Majority-answer baseline was 25%; a narrow trained candidate, not comprehension.

The following are **post-result exploratory controls** and are fixed BEFORE their execution:
1. A simple no-neural TF-IDF character 2–4gram nearest-training-prompt retrieval baseline on the same withheld original prompts, returning the nearest training answer. No category labels.
2. Saved-model accuracy with first-pass compact notes permuted among validation observations of the same length, leaving sentence text intact. Also report the original versus the original no-notes ablation. A drop due to an unfamiliar prefix is NOT semantic understanding.
3. Twelve new observations with new entity names and CHANGED syntactic wording, same four target vocabulary words. Never update the model weights. Preserve the generic last-content-word sampler; inspect its targets before interpreting this stress.
4. Do not tune after results. If lexical retrieval matches neural accuracy, the trained model has shown no practical advantage on the familiar-template benchmark.

The accepted F1 binary is not available in this runtime. No F1 continuation or retention test has occurred. All trained weights remain scratch research only.
