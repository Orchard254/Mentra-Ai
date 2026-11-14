# E119: Relationships as reusable facts — mixed results, bounded composition

## Hypothesis

Teaching an entity/relationship/value association can later help choose a missing word in an unfamiliar sentence without overwriting prior skills, and a separately learned type link can connect to that stored property without explicitly teaching the resulting pair.

## Provenance

Original research ancestor E106 is a deliberately isolated frozen surrogate, not the original unavailable E105 Academy checkpoint. Real saved E118 model and all selected prior modules E106/E108/E109/E110/E111/E112/E116/E117 are loaded and checked for unchanged hashes and old outputs. The previous E114/E115 candidate gates are not part of this inference lineage. **241,621 prior parameters per seed frozen.** None of the new experiments writes to the official Mentra model or `main`.

## Stage A — Explicit relationship teaching

Data: **60 entities** and **2 relation types** (`action`,`part`). Sample training records `bird,action,flies`, `bird,part,wings`, `fish,action,swims`, `knife,action,cuts`. **112** labeled records supplied, 8 chosen `part` relations withheld (the entity's `action` still taught). New 22,971-param associative model trained for 650 CPU updates and then frozen.

- Taught recall **112/112** for each of three seeds.
- Completely untaught edges: **0/8** predicted correctly, each seed. The supported inference API abstains from these missing edges rather than present a confident guess.

## Stage B — Independent cloze task with frozen Stage A

A 2,306-param cue neural head learned from output-word feedback on 240 entity-tagged sentence prompts to choose between the two stored relation types. **Zero changes to Stage A or earlier model weights**.

Test split by **entity identity** at the Stage B level (all test facts were explicitly learned in Stage A). Prompt entities: 30 train, 8 dev, **14 heldout**. Two relations and two new templates per relation yield **56 examples for each** new-paraphrase and new-cue split. Three saved model seeds use the *same 56* prompts in each exam.

| Comparison | Rephrased prompts | Different cue vocabulary |
|---|---:|---:|
| Neural cue + frozen learned relationship memory | **84/168 = 50%** | **126/168 = 75%** |
| TF-IDF logistic relation-cue classifier + same frozen relationship memory | **84/168 = 50%** | **126/168 = 75%** |
| Direct text-to-answer classifier, without relationship memory | **6/168 = 3.6%** | **6/168 = 3.6%** |
| Simple one-relation-for-everything baseline | **50%** | **50%** |
| Fully supervised relation-type + explicit fact-table lookup (oracle ceiling) | **100%** | **100%** |
| Deliberately permute which entity is looked up | **0/168 = 0%** on rephrased prompts | Not tested |

**Interpretation:** The subject/relationship memory materially supplies the answers; the prompt cue classifier is at best inconsistent on unfamiliar phrasings. The neural cue classifier offers **no benefit over a cheap logistic classifier**. This does NOT prove that general word meanings were learned, because the memory received all test relation values during Stage A, and a symbolic dictionary would be just as effective. No stage of original E118's semantic head was able to supply these new facts independently.

## Stage C — Two-hop recombination (post-hoc extension)

After inspecting Stage B results, constructed a separate `is-a`/type-link learning probe. Supervised **28 alias→parent links** using a new 2,509-param neural model, then froze it. Alias parts were **never taught**. Examples:

- `salmon IS_A fish` (taught Stage C) + `fish HAS fins` (taught Stage A) → **salmon HAS fins** (untaught direct pair)
- `sparrow IS_A bird` + `bird HAS wings` → **sparrow HAS wings**
- `scalpel IS_A knife` + `knife HAS blade` → **scalpel HAS blade**

Each of three seeds recalls 28/28 type links and recombines **28/28** alias-to-part answers. Permuting the parent links yields **0/28** in each seed. But a straightforward explicit graph join obtains **28/28 without any neural learning**. The graph-join mechanism is written directly into the inference code; the model is not learning the chaining algorithm. This is a concrete example of *composition from two taught links*, not a new discovery about the world. **Stage C was designed after examining Stage B outcomes and is not preregistered**.

## Failure mode and next rigorous test

- The main E119 task falls to 50% when new template wording is unfamiliar, despite full fact recall: **the cue interpreter, not fact memory, is the bottleneck**.
- New fact pairs absent from Stage A cannot be inferred reliably (0/8). The learned model can recall provided links but does not generalize to genuinely unknown relations.
- A textbook graph traversal duplicates all Stage C inferences. Robust neural/general language transfer not yet demonstrated.
- Dataset and tests authored by the experimenter, not an independent external examiner. Some action/part associations simplify linguistic or biological distinctions.

A strong next study should teach and transfer *relationship abstractions* across independently withheld entities, prompt styles, and novel relation structures without an explicit hardcoded join, and compare with simple graph traversal and TF-IDF.

## Reproducibility and controls

Saved three checkpoint lineages, real new optimizer updates, old checkpoint fingerprints, per-prompt predictions, train-only TF-IDF vectorizer reconstruction, 9 focused tests, reproducibility-run log, SHA-256 manifest and clean extraction. No paid compute. Hosted GitHub CI/full suite not run or verified.

**Verdict:** Narrow **cross-skill reuse demonstrated**, especially 2-hop association composition. **Generalized semantic learning and superior neural relational reasoning not established. DO NOT MERGE/PROMOTE.**