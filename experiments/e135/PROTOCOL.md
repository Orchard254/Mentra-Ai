# E135 — Can learned context pruning identify relevant evidence?

Date: 2026-11-14. Independent draft research experiment. This does NOT continue E132-E134 checkpoints and does not modify the accepted Mentra Academy student. Research question comes from user's observation that `type of` should guide retrieval and irrelevant contextual words should be pruned BEFORE answer wording.

## Pre-training hypothesis
A trainable token-order-sensitive evidence scorer, with a temporary read-only working memory of observed sentences, can retrieve subject-specific `type of` statements in a corpus with misleading sentence fillers. Its evidence rankings must change when crucial roles or relationship words change, while irrelevant clauses should matter less. Evidence selection, verified conclusion, and grammatical realization are separate operations.

## Setup / data
- Purely synthetic, reproducibly generated collections of **invented entity and class names**, not natural language knowledge. No pretrained language weights or external lookup.
- Training exposes candidate triples `(entity, type-of, class)` together with **one observed sentence** and a binary label of whether that sentence directly supports that triple. This IS SUPERVISED evidence selection; do not call it wholly unsupervised learning or emergent semantics.
- Several positive formulations: `X is a type of Y`, `X belongs to the Y category`, `the category of X is Y`, `X is classified as Y` (and/or other fixed common grammatical forms).
- Negative evidence includes sentences mentioning the same entity and class but denying membership, reversing their roles, stating proximity or quotation, claiming a different type, and no-match sentences. Cases with no direct support must remain unknown, not assumed false.
- Query entities and category terms at test are unseen invented names; test also contains both familiar and held-out grammatical formulations. No test world, entity, or exact sentence appears during training. Evaluation includes many distractors per memory and a counterfactual replace/swap-of-key-cues probe.
- A **candidate triple** is constructed by enumerating observed entity and category identifiers from the synthetic task generator. This is not a learned open-vocabulary question parser, nor general real-language understanding. A query `list entities of class Y` is simulated by scoring all candidate entities against all observed sentences and returning those with supported evidence.
- Input to scorer includes a generic word-ID role for unseen nouns, plus **explicit binary equality flags** indicating whether each sentence token matches the query entity/category. Thus name binding is partly engineered; quantify this as a limitation. These flags do not tell the model whether a relation holds.
- A separate sentence realization step uses a fixed template; it is not learned generative grammar.

## Frozen primary comparisons
1. Neural ordered-context scorer with learned word representations and bidirectional GRU (and max-over-evidence working memory), optimize only on supervised evidence examples. Training 1600 minibatches of 96 examples, Adam 0.002, 3 seeds (41, 42, 43), embedding 24, GRU hidden 32, max tokens 24. No fine-tuning on test cases.
2. Bag-of-words neural ablation (same word/identity markers, but no word order; shared MLP) same training budget.
3. Lexical bag-of-tokens evidence scorer by raw overlap including candidate identifiers and query relation tokens; no learned weights.
4. An explicit rule parser baseline reading only known taught relational constructions (not claimed as neural intelligence).
5. Oracle supporting evidence ceiling, derived from the withheld synthetic generator labels; not an algorithmic method.

## Metrics / decisions
- Sentence evidence pair classification on unfamiliar names, known paraphrases and held-out paraphrases separately; evaluate precision, recall and F1.
- Query-to-memory retrieval: exact top source sentence and category-to-member list retrieval, report precision, recall and F1, including false-member count and abstentions. Memory contains many irrelevant and misleading observations.
- Counterfactuals: `X is a type of Y` versus `X is NOT a type of Y` and `Y is a type of X`; irrelevant word/extra-sentence insertion invariance; report raw evidence probabilities and changes.
- Rank / explain three actual success cases and at least five failures with original raw sentence evidence.
- Inspect class leakage (all names held out) and no test-set weight edits. Report deviations openly; primary results never silently overwritten. A favorable result is **limited learned evidence selection**, NOT open-world reasoning, category discovery, or autonomous new-neuron creation.

## Safety / integrity
No autonomous GitHub merge. No use of GitHub Actions credits. Commit as a draft only if source/result audit passes local tests. Preserve original runs, including negative results. If budget requires reducing planned training, record that as a protocol deviation rather than claiming the full preregistered design was executed.