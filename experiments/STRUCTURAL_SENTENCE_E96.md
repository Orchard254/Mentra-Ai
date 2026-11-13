# Experiment E96 — Teaching more from the same sentence

**Status: exploratory; positive evidence for denser part-of-speech supervision, incomplete higher-level structure. DO NOT MERGE into Mentra's accepted learning core.**

## User research proposal

Instead of adding more labeled sentences, take each **existing** sentence and break it into parts: the identity and grammatical category of each word, its position, its subject/action/object-type role, and the pattern of the sentence. Train Mentra using the same sentences, then ask it to classify familiar words in **unseen sentences**.

## Controlled comparison

For each of five independent seeds (20261113–20261117), teach **30 ambiguous English word forms** (e.g., `paint`, `work`, `water`, `run`) as both nouns and verbs, using **480 synthetically constructed sentences** (8 noun templates + 8 verb templates per word). Reserve 120 sentences from 4 development templates and 240 test sentences from 8 completely withheld templates; every target word occurred in both roles during training. Per-seed template partitions are randomized independently for noun and verb templates. A fixed-template split was also evaluated to demonstrate the risk of an overly easy examination.

Models have the **same neural architecture**, **same initial trainable parameter values**, **same training sentences**, and **same 150 optimizer-update maximum**. All start with an identically **frozen 26-letter embedding** trained from the experimental E94 alphabet recipe, *not* an official accepted Mentra checkpoint. The old embeddings never change.

Training intervention:

1. `target_only`: just the label NOUN or VERB for the highlighted target word in each sentence.
2. `all_word_tags`: the same target label **plus part-of-speech labels for every token** (DET, NOUN, VERB, PRON, AUX, ADJ, ADV, ADP).
3. `full_breakdown`: the same target and all-token labels **plus syntactic roles** (SUBJECT, ACTION, OBJECT, ATTRIBUTE, OTHER) and a whole-sentence frame (SV, SVO, SVC, IMP). There is no token-level hidden truth label given at test time.

**Important fairness nuance:** The richer variants receive **more human-provided annotations per sentence**, not more sentences. This is additional supervision. This experiment does **not** prove that Mentra discovered new grammatical rules entirely on its own, or that labels are free to obtain. All source sentences are synthetic and sometimes semantically odd.

## Main: randomized held-out sentence patterns (five seeds)

| Seed | Target noun/verb only | All-token POS supervision | Full breakdown |
|---|---:|---:|---:|
| 20261113 | 97.92% | 92.92% | 92.92% |
| 20261114 | 80.83% | 97.92% | 98.75% |
| 20261115 | 99.17% | 99.17% | 94.17% |
| 20261116 | 100.00% | 100.00% | 94.17% |
| 20261117 | 97.92% | 99.17% | 98.33% |
| **Mean** | **95.17%** | **97.83%** | **95.67%** |

Simple **position-only label predictor**: 80.00% mean (look up training-set noun/verb majority for target index). Every word has balanced noun/verb uses, so any classifier that only memorizes the target word's overall role has a **50% ceiling** on the balanced target test. These baselines are not neural networks.

Additional generalization on held-out sentences:

| Task (new sentence patterns) | Stronger supervised condition | Five-seed mean | Train-set majority-class baseline |
|---|---|---:|---:|
| Tag each token's part of speech | All-token POS supervision | **75.95%** | 25.49% |
| Identify token subject/action/object-like role | Full breakdown | **68.69%** | 36.31% |
| Identify whole-sentence frame | Full breakdown | **74.50%** | 47.50% |

These last three tasks were **explicitly labeled in training**. Their measured generalization is encouraging but does not yet demonstrate genuinely emergent language understanding. Exact token tags sometimes diverge from natural-language annotation standards; the synthetic labels are a teaching scaffold.

## Easy fixed-template control

With a fixed easier train/development/test template arrangement, the target-only classifier reaches **100% across all five seeds**, all-token supervision also reaches **100%**, and full breakdown reaches **99.75% mean**. This illustrates why relying on a single friendly sentence arrangement can exaggerate progress.

## Research verdict

- **PASS:** Use **the same input sentences** to teach more explicitly labeled components. All old alphabet weights remain unchanged; all-token POS improves average held-out target-role accuracy over sparse target supervision in this toy setting.
- **NOT A GENERAL PASS:** The all-token model misses 95% in one seed (92.92%), while full breakdown misses 95% in three seeds. **None** is ready for promotion as a universally reliable grammar capability.
- **NOT YET MASTERED:** Subject/action/object role accuracy (68.69%) and sentence-pattern accuracy (74.50%) remain below the 95% target.
- **NO STRONG CLAIM ABOUT COMPUTE OR CAPACITY:** Runtimes are similar; richer labels may add annotation expense and auxiliary training work. E94's frozen JOIN module was **not** reused in this controlled study, only its frozen letter-foundation recipe.
- **NOT A BLIND EXAM:** The experiment, including a more demanding randomized-template split, was designed and iterated locally after inspecting some exploratory outcomes. Effective template diversity is just **eight distinct held-out template shapes per seed**, repeated with 30 taught words; many outputs are correlated. We need a truly unseen, independently prepared test.

**Next gate:** Pre-register new naturalistic sentence templates with careful grammatical annotations, including passive voice and genuine word-role ambiguity; first freeze high-quality noun/verb recognition, then independently validate *all-token* tags and actor–action–object roles before freezing those capabilities. Preserve older frozen modules and report the extra annotation effort.

## Reproduction

From a Python 3 + PyTorch + pytest environment in a repository branch containing E94's experimental alphabet module:

```bash
python experiments/structural_sentence_e96.py --seeds 20261113 20261114 20261115 20261116 20261117 --steps 150 --template-split rotated --output e96_rotated_results.json
python experiments/structural_sentence_e96.py --seeds 20261113 20261114 20261115 20261116 20261117 --steps 150 --template-split fixed --output e96_fixed_easy_control.json
python -m pytest tests/experimental/test_structural_sentence_e96.py -q
```

**Focused local tests: 6 passed.** Full repository suite and hosted GitHub CI not verified.
