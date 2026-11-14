# Mentra E132 — Observation-first reusable pattern discovery and working-memory prediction

**Result: primary neural hypothesis FAILED.** Three actual trained models reliably fitted many masked tokens from seen sentences, but performed substantially worse than simple lexical retrieval on new arrangements and did not consistently infer withheld categories. **Research draft only; do not merge/promote.**

## Scientific question
Test the user's hypothesis: given only repeated well-formed observation sentences, a learner should stabilize reusable letter/word identities, use their connections to rank missing-word possibilities in working memory, and propose a new category link by analogy (e.g. goat and cow both share properties, cow is animal -> goat may be animal), without immediately modifying stable weights after each new prediction.

## What this prototype REALLY implements
1. English A–Z fixed. Words are delimited by spaces and discovered as repeated substrings by a deterministic registry (>=3 occurrences). **This is not neural neuron birth and does not prove automatic segmentation from raw characters.** All 63 distinct observed words pass the threshold.
2. A small **trainable attention-based masked-word neural network** (48-dimensional word embeddings, positional embeddings, attention, softmax, ~number of parameters recorded in result JSON). On fully observed raw training sentences, it randomly hides one token and learns to recover the withheld token. No separately authored missing-word-answer lesson or category-truth target is supplied to this optimizer.
3. Inference **does not update stable weights**. A read-only learned-representation sentence memory indexes all previously observed token contexts. Similarity can retrieve candidate words; a fixed neural/memory fusion optionally reranks candidates. In a separate plain-text control, TF-IDF retrieves raw observed contexts. A *provisional log* flags uncertain hypotheses; **none is consolidated**, and the script does not allocate new trainable neurons for failures.
4. All three withheld target entities goat, tractor, cactus appear often in ordinary property observations; none occurs in its corresponding class statement in training. Class labels for cow/sheep/horse, truck/bus/car, and rose/lily/fern appear in fully observed text. The grouping by shared contexts is an inductive hypothesis, not independently verified real-world knowledge.

## Data and integrity
- **585 observed sentences** (**531 unique**), **63 registered words**, **26 fixed character symbols**.
- Three independent PyTorch random seeds **1301, 1302, 1303**, **450 optimizer steps each**, batch size **96**. All checkpoints have actual parameter arrays, recorded SHA-256 weight fingerprints.
- Fact test: **216 missing-word probes per seed** = **648**; novel *sentence arrangements* but often an earlier observed same entity/property fact. This measures template transfer, not unseen facts.
- Category analogy test: **9 probes per seed** = **27**; 3 withheld entity/category pairs × 3 prompt templates. Only **three distinct entity/category truth facts** are tested. Treat variance across phrasings/seeds as correlated, NOT 27 independent discoveries.
- Training-example mask diagnosis: 300 random masked probes drawn from already observed sentences (NOT heldout); 225/300, 231/300, 251/300 for seeds 1301/1302/1303. A low training loss and better training reconstruction do NOT establish transfer.
- The original run used malformed synthetic sentences; after auditing the problem, we committed **PROTOCOL_AMENDMENT.md** with grammar-only fixes before retraining, preserved original results under **first_run_grammar_flaw/**. Do not quietly conflate the original and corrected runs. All figures below are corrected-run results.

## Exact findings — all 3 seeds aggregated

| Missing-WORD model | Fact probes correct /648 | Category probes correct /27 |
|---|---:|---:|
| Learned neural masked-token attention | **90 (13.89%)** | **9 (33.33%)** |
| Neural + neural-vector read-only working-memory fusion | **88 (13.58%)** | **9 (33.33%)** |
| Neural-vector working memory alone | 71 (10.96%) | 11 (40.74%) |
| Neural + simple lexical retrieval fusion (additional programmatic ablation) | 99 (15.28%) | 10 (37.04%) |
| Two-sided local n-gram control | 312 (48.15%) | 9 (33.33%) |
| **TF-IDF observed-text retrieval** | **543 (83.80%)** | **15 (55.56%)** |

The **neural+learned working-memory combination does not improve generalization**; in one case it worsens it. TF-IDF is drastically stronger on this toy setting. The preregistered gates (>=80% fact, >=6/9 categories/seed, beat lexical retrieval) are NOT met. All 27 neural category judgments were marked provisional by the fixed low-margin/low-confidence rule; none was promoted to durable knowledge. Any percent on category probes is unstable given just three target categories.

A **programmed symbolic property-overlap control** also guessed the withheld group correctly for **goat=animal, tractor=vehicle, cactus=plant (3/3)**. It derives exemplar labels from observed text and shared properties, but is supplied a set of candidate entity words plus handcrafted verb/phrase extraction. This demonstrates that context overlap is sufficient for these *particular generated cases*, **not that the neural learner discovered this abstraction** or that such inference is safe in the world.

## Concrete observation
On the corrected evaluation example **"The goat eats ____ outside today"**, the correct word is `grass` (the property was visible repeatedly in observed training sentences). The three neural models instead output `parks`, `rests`, or `car` (varying by random seed); simple textual retrieval outputs `grass`. On **"The goat is a type of ____"**, the answer expected by the generator is `animal`, but the neural models chose `plant`, `vehicle`, and `plant` respectively.

Why? Inspection of the trained attention weights shows several category prompts assign a large fraction of attention to syntactic filler such as `the`, `a`, `of`, `classification`, rather than reliably switching on the subject (`goat` vs `tractor`). For some seeds the category probability distributions barely change when only the subject changes. The network has learned local grammar/frequencies without a reliable reusable entity-to-property representation. This is a descriptive observation, NOT proof of a unique causal failure mechanism.

## Boundaries and lessons
- Repeating words (or even reproducing observed masked words) does not guarantee reusable representations and analogy. Our proposed first stage **has not qualified**.
- A small learned-embedding retrieval pool alone is not enough; similarity can select the wrong context. Our algorithm never learned an explicit *which evidence is relevant for this target?* operation.
- A tiny system capable of extracting property overlap can infer the heldout classes in this controlled world, but it currently uses a *programmed* extraction rule. The genuine next question is how to learn that evidence-selection structure from raw sequences and validate it on an independently designed environment.
- All observations share template-generated grammar and limited vocabulary; source is artificial, not naturally collected; train and test structures share many facts. The labels goat/tractor/cactus were evaluator world assumptions; unobserved target taxonomies are not proven truth by similarity.
- No test of genuine automatic neuron creation, stable long-term plasticity, production language understanding, human-like working memory, novel visual/audio learning, or official Academy F1 skill retention.

## Reproducibility
Run from a Python environment with PyTorch, NumPy, SciPy/Scikit-learn, and pytest:

```bash
python e132_foundation.py --steps 450
python e132_working_memory.py
python diagnose.py
python -m pytest -q test_e132.py
```

- The local focused suite passes **8/8 tests** (includes negative-label leakage, stable weights, and read-only working-memory checks).
- Training outputs: `seed_{1301,1302,1303}_neural.pt`, `RESULTS.json`, `RESULTS_MEMORY.json`, `DIAGNOSIS.json`, `OBSERVATIONS.txt`. The original flawed-run results are retained in `first_run_grammar_flaw` separately. The ZIP includes a manifest and clean reproduction logs.
- The full GitHub Action suite was not executed/verified due previously reported Actions credit shortage.

**Verdict: NOT QUALIFIED.** A key negative finding: under these data and architecture choices, a self-supervised word predictor can fit observed text yet fail to derive the transferable structure the user wants. This is more informative than merging another untested mechanism. Future work should address *learned entity/property binding and relevance-gated working memory*, with stronger baselines and truly withheld patterns, before introducing broad semantic understanding.