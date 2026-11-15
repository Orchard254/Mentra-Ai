# M001-R3: Native model learning from stored observations — result

**Date:** 2026-11-15. **Disposition: RESEARCH-ONLY CANDIDATE, NOT ACCEPTED; reading comprehension NOT demonstrated.**

## Why this work exists

M001 R0–R2 has been a programmed document reader (sentence splitting, source memory, guarded relation forms and provisional comparisons). The owner correctly asked whether *Mentra itself* learned these capabilities. It had not. R3 is a narrow bridge: it uses the **exact maintained native MentraLM architecture** and byte tokenizer, training its weights on a self-supervised missing-word task constructed from the M001 SQLite observation ledger. The model itself—not a hardcoded response rule—produces the learned outputs.

The bridge is deliberately **scratch-only** because the accepted F1 student checkpoint binary is not available in this runtime. F1 continuation, prior-skill retention and Academy promotion are not claimed. No accepted weights were loaded or changed.

## What was programmed versus learned

**Programmed:** reading sentences, storing them in SQLite, the note preview, selecting the last suitable content word, masking that word, defining the `MEM / READ / WORD` prompt, the answer-only cross-entropy objective, optimizer, and test conditions. The model is **not** discovering these algorithms on its own.

**Learned:** 46,800 weights in the **native causal Transformer** were updated with AdamW for 120 steps in each of two independent scratch seeds. The learned model generates completion bytes without querying an answer database. Weight fingerprints changed and the exact saved checkpoints were restored with `torch.load(weights_only=True)`.

## Primary fixed development test

Six fictional source documents: 4 training documents (80 observations), 2 heldout documents (24 observations); novel entity identifiers in heldout, but **the same four sentence constructions** and target-answer vocabulary in both splits. Each target word was mechanically removed from a source sentence. No explicit category or relation IDs were provided.

| Measure | Seed 17 | Seed 29 |
|---|---:|---:|
| Native model parameters | 46,800 | 46,800 |
| Optimizer updates | 120 | 120 |
| Validation word loss, before | 5.55346 | 5.52651 |
| Validation word loss, after | 0.02688 | 0.02495 |
| Heldout exact completions (first 20), before | 0/20 | 0/20 |
| Heldout exact completions (first 20), after | **20/20** | **20/20** |
| Majority-answer baseline | 5/20 | 5/20 |
| Matching same-length known notes, permuted | **20/20** | **20/20** |
| Out-of-distribution unknown-note prefix | 0/20 | 0/20 |

The permutation control matters: an unknown-note prefix is OOD and **cannot** establish that Mentra learned to use its temporary memory. After permuting **existing familiar note strings**, the model retained all 20 completions. **There is no demonstrated causal benefit from matching the correct note.**

The first training report erroneously inferred note usefulness from the OOD unknown-prefix result. The primary reports and checkpoints were preserved under `PRIMARY_BEFORE_NOTE_AUDIT/`; the code was corrected and the same two seeds rerun, with **bit-identical final native-weight fingerprints** to the original. The original and revised records are both available in the local research archive.

## Post-result frozen harder controls

Control plan was committed separately **before** these additional checks ran: `agents/tasks/READING_NATIVE_CONTROLS.md`. Evaluated saved native weights without further training.

| Controlled condition | Seed 17 | Seed 29 | Character 2–4gram nearest-prompt lexical retrieval |
|---|---:|---:|---:|
| New entity identifiers, **old sentence forms** | 20/20 | 20/20 | **20/20** |
| New entity identifiers, **new sentence forms** | **0/12** | **0/12** | **12/12** |

The lexical baseline is a cheap surface matcher exploiting the very small fixed relation/answer vocabulary and is **not understanding**. But it eliminates the evidence that neural learning currently improves the task over a simple retriever. These are exploratory diagnostics, not a changed acceptance gate.

**Interpretation:** native weight updates demonstrably learned a restricted, reusable mapping from familiar wording to missing words. The model did **not** learn invariant semantics across new word order, and its temporary notes have not been shown to improve predictions. This is real but narrow statistical learning. Do not call it autonomous pattern discovery, comprehension, or continual learning.

## Verification and safety

- Exact canonical native Transformer Git blob: `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`. Byte tokenizer: `064298cd83a4a005db1e4841ffebf7396ecea820`. Neither is changed in the Git PR.
- Isolated native training and reading test suite: **40/40 passed** (34 R0/R1/R2 tests plus 6 R3 native-training tests). Includes native real autograd updates, source SHA/span integrity, split overlap, empty output refusal, explicit `--research-only`, and safe checkpoint restore. `python -m compileall` succeeded.
- No CI credit consumption or paid cloud training. No weights committed to Git; only training adapter and evidence.
- Full installed-repository `pytest -q`, CLI integration and independent reviewer remain pending because the local runtime cannot clone GitHub. `main` branch protection also remains a separate G00 gate. Keep all stacked PRs as **draft** until qualified.

## Next engineering decision

Stop adding hand-written semantic heuristics. The next **learning** milestone should use the *one accepted student* and ask whether observation-conditioned neural practice can improve a genuinely new task **and retain F1**. Until the accepted F1 checkpoint is securely available for verified lineage/retention, R3's scratch candidate is a **research comparator only**. A learned memory representation must measurably beat simple retrieval and survive changed sentence forms before becoming part of the accepted learning path.
