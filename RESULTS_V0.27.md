# Mentra V0.27 — Can a sentence-level relationship record replace direct questions?

**2026-11-04 | Completed exploratory CPU study, independently rerun. Negative result for the naive four-slot record target. Official Mentra V0.3 unchanged.**

## Why this experiment

The user's key idea is that a sentence contains many potentially reusable relations. Instead of training the model to answer each small question independently, we tested whether it could first extract a compact record of four facts, from which a deterministic downstream component could answer several questions. This is a *first controlled step*, **not** autonomous self-questioning, a semantic understanding milestone, or an architecture change.

Example from the synthetic generator:

```text
Sentence: moru was not hit by veka.
Ground-truth relationship record: veka|moru|hit|1
Schema: agent|patient|action|negated_bit
```

The oracle-derived question catalogue includes *Who acted? → veka*, *Who was affected? → moru*, *Was the event negated? → yes*, *Is moru the agent? → no*, and *What color was the patient? → not stated*. The final query is **unknown from the sentence**, not a license to invent a color. **These questions come from deterministic ground-truth templates, not from Mentra's own question-generation capability.**

## Frozen design and reproducibility

- Frozen before optimization: [`BENCHMARK_V0.27_RELATIONAL_RECORD_PROTOCOL.json`](BENCHMARK_V0.27_RELATIONAL_RECORD_PROTOCOL.json). Protocol self-hash: `bbee4e54ee8612e2072846b94ebdeda48f3cc9f3a46960725ecd7f4eec28738c`.
- Exact frozen code: [`mentra/relational_records_v027.py`](mentra/relational_records_v027.py); SHA-256 `e5087ef9c95198936c39018469d8b9f058a5cc6cd831ccb3cc8377f24b8a22e8`.
- Verified immutable source checkpoint: `checkpoints/seed1012/mentra-v0.10-contrastive.pt`; SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`.
- Two **optimizer seeds** (2701 and 2702) sharing one original pretrained initialization; 160 steps per arm, batch size 16, AdamW at 0.0001, global clip 1.0, two CPU threads, **640 total optimization steps** across both arms and seeds.
- The two arms use identical event/form/role sampling and 40 older-skill rehearsal steps, and receive 120 new-task steps. The *direct QA* arm predicts one prompted field at a time; the *relation record* arm predicts `agent|patient|verb|0/1` in one response. **The amount of target supervision differs, and the record answer is longer and harder to generate**—this is a diagnostic, not an effect-size estimate for a fair matched-information comparison.
- Twenty-four training event orientations, 20 held-out event orientations with disjoint unordered actor-pair/verb combinations, and 8 examples containing names excluded from this task's training. Four sentence constructions per event: active/passive × positive/negative. The previously unseen `Now ` prefix is a separate stress probe. These experiments reuse a family of synthetic constructions broadly similar to exposed V0.25–V0.26 work, so the held-out data is **not** a pristine independent final benchmark.
- No model weights saved, no checkpoint selected, no independent final split scored, and no released model promoted.

## Measured results

Each denominator is the *sum of evaluations on both optimizer seeds* using the same event groups; this is **not 160 independent sentences**.

| Evaluation | Direct QA, all four correct | Relation record, all four correct | Strict record syntax parsed |
|---|---:|---:|---:|
| Training events | 73/192 | 3/192 | 45/192 |
| Held-out event combinations | **29/160** | **0/160** | 35/160 |
| Events with new names | 0/64 | 0/64 | 8/64 |
| Held-out sentences with unseen `Now ` prefix | 5/160 | 0/160 | 2/160 |

Held-out per-role exact accuracy out of 160 role queries / extracted fields per arm:

| Role | Direct QA | Parsed record arm (invalid records count as wrong) |
|---|---:|---:|
| Agent | 106/160 | 35/160 |
| Patient | 65/160 | 8/160 |
| Action | 155/160 | 2/160 |
| Negation | 157/160 | 19/160 |

The direct QA result itself is weak: only 29/160 whole-sentence successes on recombinations, and none on new-name events. The record arm struggled first to generate the strict `|`-delimited target, and even syntactically valid records rarely contained the correct roles.

- Supervised answer bytes (two seeds combined): **27,793** direct QA versus **73,629** record; the record arm received approximately **2.65×** the number of answer bytes and used more padded input-token slots (208,976 vs 248,976). Equal optimizer steps are **not** equal output-target complexity, supervision or runtime.
- A simple hand-coded parser that already knows these four synthetic grammar rules would be a strong reference; a fully scored symbolic baseline was **not executed**, so no symbolic accuracy is claimed.
- The record-plus-resolver pipeline mechanically answered 169/1,120 oracle-generated held-out questions correctly. These totals are misleading as a neural score because some questions, especially the unspecified-color `not stated` control, are answered by the external resolver, **not by Mentra**. The primary score is exact relationship extraction above.
- Source's small prior-order `last_action` sentinel was 4/8. Direct QA ended at 5/8 on both seeds; record supervision ended at 4/8 and 2/8. Several other old-skill sentinel scores were already near zero at the source, so these checks cannot demonstrate safe knowledge retention. Copying stayed 12/12.

## Integrity and CPU efficiency

Four fast tests in `tests/test_relational_records_v027.py` passed. The protocol verified its own canonical JSON hash, frozen code checksum, original checkpoint checksum, split isolation and training context-length constraint. A separate execution reproduced **every non-timing output field exactly**. The initial 640-update CPU run took **19.782 seconds** by the script's measured clock. The separate rerun report is redundant and not committed.

```bash
python -m pytest -q tests/test_relational_records_v027.py
python -m mentra.relational_records_v027 --protocol BENCHMARK_V0.27_RELATIONAL_RECORD_PROTOCOL.json --output benchmarks/v0.27_relational_records.json
```

## Decision: reject premature multi-slot supervision

**Do not promote or enlarge Mentra because of V0.27.** The idea that a sentence should support a reusable semantic representation is still worth investigating, but a naive serialized four-slot answer is an objectively poor teaching objective for the present small byte-level student and short training budget. This study **does not show that all relational learning is inferior to direct QA**; it shows that one specific implementation fails to reach competence.

The most efficient next learning gate is to reduce output complexity before introducing more linguistic patterns: first compare copying *one* explicit role with predicting a *two-slot agent–patient relation*, controlling for answer bytes/sequence length as far as possible. Verify counterfactual actor/patient swaps and lexical recombinations, test the record format itself without semantic extraction as a control, include a rule-parser baseline, and preserve older skills. Only then consider actions, polarity, temporal links, uncertainty and learned question generation. Any future question catalogue must separate **oracle-generated questions** from **student-generated questions** and assess correctness, answerability and abstention independently.
