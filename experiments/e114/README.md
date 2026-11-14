# Mentra E114 — Learn when to ask another skill for help

**Research experiment, not an officially accepted Mentra Academy skill.** The complete package is a continuation of the **E106 surrogate** checkpoint lineage; the authentic E105 checkpoints are unavailable. **No changes to `main` or prior neural weights.**

## Goal

Given a frozen E109 reversal output, learn to decide **whether to request** help and **whether to accept** a correction from frozen E112 word memory. This is an attempt to replace part of E113's hand-tuned decision rule with a new neural gate, **not** to learn the correction generator or to retrain earlier skills.

## Reproduce

Requirements: Python 3.13 (3.11+ likely), `torch`, `pytest`, `cmudict` already installed in the local research environment. From the **extracted ZIP root**, which includes `mentra_e106/`, `mentra_e108/` ... `mentra_e113/` and `mentra_e114/`:

```bash
python -m pytest -q mentra_e114/test_e114_help_router.py
python mentra_e114/e114_predict.py licnep --seed 1301
python mentra_e114/e114_predict.py noitarepsaxe --seed 1302
python mentra_e114/BUILD_REPORT.py
python mentra_e114/e114_help_router.py --seed 1301  # retrains E114 gate, 250 updates
```

The inference CLI uses **only the instruction input and frozen model predictions**, not the correct word as a label. It will **not** correct the two original E109 historical errors; this failure is real and documented.

## Method

- Frozen: **149,039** parameters across six earlier neural components and the E112 masked-word memory head, on each of the three E106 surrogate seeds.
- New: **1,250** parameters in a dual neural decision head. One head estimates when to request help from features of the E109 output; a second uses the E112 proposal and confidence features to decide whether to accept it.
- Teacher labels: whether accepting the candidate would actually fix the output. Only the **gate** is supervised; all prior components retain immutable weight and prediction hashes.
- Training: 64 familiar bank word types plus 290 OOV word types; dev 24 + 105; exam 26 + 127. Unfamiliar word types include real words one edit away from familiar words, creating hard cases where the older memory head confidently suggests the **wrong** known word.
- E109 normally reverses almost all words correctly. To obtain enough corrective examples, most training/evaluation mistakes are deliberately induced by sampling a non-greedy character from E109's *own output distribution* at one position. **Do not confuse these with natural E109 mistakes.**
- A second confirmation uses the same 26 familiar target words but different induced corruptions; its 322 OOV word types are disjoint from the first exam, including 52 invented one-substitution decoys. No result of the exam was used to tune the gate thresholds; thresholds chosen on dev only.

## Headline test results, pooled over three saved model seeds

| Probe | E114 learned gate | E113 fixed rule | Observation |
|---|---:|---:|---|
| Familiar target words, induced errors, held out from gate teaching | **382/468 (81.6%)** | **457/468 (97.6%)** | E114 is less willing to accept valid corrections |
| Repeated unseen corruption patterns, same familiar target identities | **259/312 (83.0%)** | **306/312 (98.1%)** | Not an independent lexical exam |
| Separate 322 OOV words/seed, mostly deliberately corrupted outputs | **965/3,864** | **960/3,864** | E114 damaged 0 *originally correct* outputs; E113 damaged 5 |
| Original E109 historical greedy outputs (real and nonce) | **796/810** | **798/810** | E114 missed both historical fixes |

The induced OOV aggregate is intentionally not a meaningful standalone accuracy: most examples contain a deliberately injected character error and the fixed memory head cannot restore genuinely unseen lexical identities. We assess **damaged originally correct answers** and **unwarranted changes** separately. Across both saved known-word exams, neither policy broke a formerly correct answer.

**Strong controls:** always accept memory proposals; keep original; fixed E113 uncertainty rule; choose the higher-probability E109 character. All are reported with full per-case evidence in `results/seed_*/report.json` and `results_summary.json`.

## Decision

**E114 fails its main improvement gate. Do not merge or promote as a breakthrough.** It proves a small decision network can be trained on frozen components and can abstain from harmful memory proposals on this test, but it cannot fix the real errors that motivated the experiment, nor does it beat the earlier hand-written E113 rule in total correction accuracy.