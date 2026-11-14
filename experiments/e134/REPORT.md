# E134 — Can Mentra give a list of animals?

**Outcome: Cannot perform the literal instruction.** Existing E132/E133 models can only predict one masked word from a fixed learned vocabulary. `give me a list of animals` is not a supported operation: `give`, `me`, `list`, `animals` are all outside the lexicon, and the model has no multiword decoder.

## Closest faithful probe (no training or candidate filtering)

Prompt: `the [MASK] is a type of animal`, and two observed paraphrases. All 63 registered words are legitimate candidates. The top five of the *original E132* three neural checkpoints:

| Seed | Highest-ranked five words |
| --- | --- |
| 1301 | car, rose, bus, truck, lily |
| 1302 | truck, bus, horse, rose, car |
| 1303 | bus, truck, car, sheep, lily |

**None puts an animal first** on this common inverse-classification frame. A paraphrase such as `the classification for the [MASK] is animal` does sometimes return horse or sheep first, meaning the result is highly sensitive to wording. The full rankings and raw model probabilities for *all three variants across E132 and all E133 training arms* appear in RESULTS.json.

## Why it happens

The original E132 training corpus explicitly states that **cow, sheep and horse** are animals. Goat is intentionally category-untaught (although its property sentences are present). Simply extracting exact teaching statements from those observations yields the known list `cow, horse, sheep`; this extraction is a trivial software baseline, **not a neural Mentra answer**.

The same `the [MASK] is a type of ...` prompt was rerun for `animal`, `vehicle`, and `plant`. For **all 12 checkpoints** (3 E132 initial weights plus 3 seeds x E133 A/B/C), the highest-scored word remained identical across all three category substitutions. The full probability distributions are also close: animal↔vehicle total-variation distances range ~0.004–0.034; animal↔plant ~0.002–0.048. This is strong diagnostic evidence that the classifier **does not condition entity retrieval sufficiently on the category word in this sentence frame**.

E133's further training primarily masked category outputs (predicting `animal` from `cow`) rather than the reverse (predicting `cow` from `animal`); therefore, that training alone did not directly teach category→member retrieval, despite earlier random masking providing some inverse exposure. In E133 arms, the output sometimes becomes `category`, `animal`, or `plant` instead of an entity. Calling the top-k predictions an animal list would hide this error.

## Next controlled question

Before more complex analogical reasoning, we should introduce an **explicit category→member retrieval and variable-length list output task**, with training from observation pairs and an inspectable working-memory query. Test (a) known taught animals; (b) withheld goat as provisional hypothesis from shared properties; (c) novel sentence phrasing; (d) contrast animal/vehicle/plant lists and false-member rate. Compare against a simple extraction/lookup baseline. Do not change parent weights until a new protocol is committed and genuine generalization is tested.

## Provenance and limits

Exploratory, user-proposed post-E133 diagnostic — **not preregistered**. No optimizer steps, model changes, or official Academy integration. Exact original parent model weights are loaded and SHA256 checked; results are produced from saved checkpoints. All test sentences are synthetic and from the original experimental family. GitHub Actions were not invoked. **Do not merge/promote.**