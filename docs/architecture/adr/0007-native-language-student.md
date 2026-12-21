# ADR 0007 — Native V2 language student and V1 compatibility boundary

Status: owner-selected architecture from issue #143; compatibility record pending
maintainer review under issue #144 PR A. No V2 implementation or acceptance yet.
Date: 2026-11-15. Authority: https://github.com/Orchard254/Mentra-Ai/issues/143

## Decision and scope

Implement the selected project-owned decoder-only causal pre-norm Transformer in
PyTorch, initialized without pretrained weights. Use RoPE, RMSNorm (eps 1e-5),
SwiGLU, residual connections, causal scaled-dot-product attention and tied token
embedding/logits weights. Target: 6 layers, width 384, 6 heads (64/head), FFN 1024,
context 1024, vocabulary 4096, dropout 0.0. Disposable CPU smoke: 2 layers, width
128, 4 heads (32/head), FFN 352, context 128, same vocabulary and tokenizer
interface. Smoke weights cannot be an accepted V2 student. Use bias-free attention
and feed-forward projections, affine RMSNorm scales and RoPE base 10000 as ordinary
implementation details; test the exact parameter count in PR B2. For these choices
the expected count is 12,194,688 target and 926,336 smoke (shared embedding counted
once); PR B2 verifies these against instantiated models. The earlier PR A target
count (12,192,000) was an arithmetic error; dimensions remain unchanged.

Train an offline deterministic byte-level BPE on approved training-only sources.
Reserve PAD=0, BOS=1, EOS=2, DOCSEP=3, raw bytes at IDs 4..259; deterministic
frequency ties use lexicographic byte-pair ordering. The 4096-ID interface includes
fallbacks and specials. Tokenizer fitting must have enough distinct merge pairs to
reach 4096: fail clearly on insufficient fitting text, never fabricate unused
merges or silently fit validation/sealed text. Synthetic unit fixtures may exercise
a smaller requested fitting vocabulary but cannot create a canonical tokenizer.
Decode unseen UTF-8 reversibly via byte fallback, with explicit special-token
handling. Freeze vocabulary, ranked merges, special IDs, source digests and SHA-256
before canonical initialization. No required UNK, network tokenizer, pretrained
weights, grammatical rules, relation dictionaries or retrieval at inference.

## Compatibility and evidence

V2 is a new lineage, not a V1 checkpoint migration. Preserve existing neural, lesson and checkpoint source
and research evidence pinned by `architecture/v1-preservation.json`; the test checks
normalized text bytes without opening sealed examples for model/data selection.
CLI/runtime adapters are excluded from source pins so they can later route explicit
V2 commands without changing V1 neural/lesson code. The accepted F1 artifact digest remains
`26dfe6a9c590b5e730069aee0966d4ca0458da92dcc11bdeb7a6b610a1cc6623`;
its weights remain
`ee76ca7a59cfdcde92a3bbd43709e11ef76e09e5f0bd8c1e2ede3a2f52a325ea`.
No checkpoint binary is provided by the clone. Preservation of its hash-only
acceptance record does not prove local possession or restoration of that binary.
Existing V1 tests, model, tokenizer, lessons and checkpoint loaders remain intact.
Use a distinct `mentra-native-v2` checkpoint schema and reject cross-version loads;
never perform weight surgery. F1 acceptance remains V1-only, F2 remains NOT
qualified. PRs #139–#142 stay unmerged. Archive commit
`606169f40461ac0fc3e27b7f38beade5edcd1df1` remains the historical reference.

## Proposed curriculum contract amendment — review required

Issue #143 selects progressive natural-text next-token exposure for V2. Propose a
separate V2 curriculum record with bounded lessons: letters/sequences/words,
varied sentences, stories, paragraphs/topics, then deliberately specified later
semantics/instructions/reasoning. Parallel early language exposure is DEVELOPMENT
ONLY until this amendment is reviewed. It neither graduates nor reorders legacy
F1/F2/F3/F4/K0 evidence. Keep the binding legacy learning contract unchanged; no
V1 acceptance transfers to V2. Worked examples and guided practice may be declared
text later; they cannot replace neural predictions with Python rules.

## Training, continuation and evaluation contract

Continuous autoregressive next-token cross-entropy, correct one-token shift, PAD
ignored, explicit EOS and document boundaries; initially no cross-document packing.
AdamW: peak LR 3e-4, betas (0.9, 0.95), eps 1e-8, decay 0.1, grad clip 1.0,
seed 42; linear 2% step warmup then cosine decay to 10% peak. Sequence sampling
starts at 128, then 256/512/1024 without model-shape changes. Budgets follow measured
throughput and approved data, not promised capability. CPU first; mixed precision
requires compatibility verification.

Probe CPU, available RAM, GPU/VRAM and measured throughput before nontrivial
training. Disposable target profiling is not canonical initialization. Report
measured infeasibility and stop before creating canonical weights if needed; do
not substitute another target or spend on compute. Tokenizer freeze precedes
canonical lineage creation. Data sources require license, provenance, hash,
language, stage, dedup/version metadata; split source/story/document before any
windows, audit template families, keep development and withheld evaluation apart.

Exact recovery requires identical data, optimization schedule, optimizer and RNG
state. New-lesson continuation requires the latest accepted V2 weights, a new
lesson/source digest and explicit optimizer handling. Save atomic immutable
parent/child candidates, optimizer/RNG, config/tokenizer/source hashes, global
steps/tokens, loss history and sampling manifest. Start new-lesson replay at 15%
of token presentations from previous lessons; account for it explicitly. Failed
mastery or retention never overwrites the accepted parent. No unreviewed promotion.

Milestones: gradient/loss/recovery plumbing; familiar-type held-out prediction;
short sentences; connected sentences/paragraph on topic; later advanced tasks only
after prerequisites. Record held-out next-token loss, prior-checkpoint retention,
unedited samples, repetition and human syntax/completeness/topic review. Weight
changes and train loss alone establish neither understanding nor mastery.

## Exact implementation map (planned, not activated)

All paths below are inside existing domains under `src/mentra/`. Keep Python files
below 400 lines and register each implemented file with its tests when it lands.
Version is a class/config/schema field, not a new top-level package or numbered
filename. `architecture/modules.json` remains the sole executable domain registry;
this map does not activate reserved domains or create placeholder modules.

| Stage | Planned source path | Contract and tests |
|---|---|---|
| B1 | `tokenization/bpe.py` | ByteBPE tokenizer, deterministic training/freeze, UTF-8/OOV and source-only tests in `tests/unit/test_bpe.py` |
| B2 | `modeling/language.py` | LanguageConfig/LanguageModel, locked target/smoke, causal gradients, tying, count and state restore in `tests/unit/test_language.py` |
| C | `data/documents.py` | Licensed document records, splits/dedup, boundary-safe windows in `tests/unit/test_documents.py` |
| D | `infrastructure/hardware.py` | Feasibility probe, no canonical lineage or spending in probe; `tests/unit/test_hardware.py` |
| D | `training/language.py` | Shifted next-token training, optimizer schedule and exact recovery; `tests/unit/test_language_training.py` |
| D | `artifacts/language.py` | V2 strict schema, atomic lineage, tokenizer/config/source integrity; `tests/unit/test_language_artifacts.py` |
| D/F | `inference/language.py` | Standalone token generation with no teacher; `tests/unit/test_language_inference.py` |
| E | `curriculum/planner.py` | Separate V2 prerequisite/acceptance record; activates domain with `tests/unit/test_curriculum.py` |
| E | `training/continuation.py` | New lesson API, declared replay accounting, rollback; `tests/unit/test_continuation.py` |
| E/F | `evaluation/language.py` | Next-token/retention diagnostics, staged samples/review; `tests/unit/test_language_evaluation.py` |
| D/F | `interfaces/language.py` | Explicit V2 commands routed by existing CLI; `tests/unit/test_language_interfaces.py` |

Integration tests will exercise approved documents -> frozen BPE -> native gradients
-> atomic restore -> independent generation -> new lesson from same weights ->
retention rejection/acceptance, with a disposable smoke lineage. The `memory` domain
stays reserved: initial retention uses declared rehearsal and checkpoint rollback,
not an invented memory architecture. Semantic/reasoning work needs later measured
behavior and new specifications, not speculative stubs.

## Delivery and rollback

PR A (this record and preservation tests) needs owner/maintainer review before B1
and B2 per #144. Then implement #145, #146, #147 and #148 sequentially in bounded
reviewed branches/PRs. G00 / #45 remains open; this documentation and its tests do
not pass any delivery or Academy gate. No unattended merge, paid jobs, deployment,
data purchases, private uploads or public weight release. Run local installation,
doctor, pytest, build and targeted checks; attach SHA, environment, commands, exit
codes and logs. Linux CPU evidence must not be labeled Windows evidence.

Rollback PR A by reverting its added record/tests and documentation pointers. No
runtime state or weights change in PR A. Later V2 rollback leaves V1 intact and
restores the last accepted V2 pointer without deleting rejected candidates.

## Owner review update (2026-11-15)

The owner explicitly instructed: "just skip reviewer, you can be, no need".
Sol self-reviews this record and subsequent stages; no independent-review claim
is made. The separate V2 development curriculum amendment may proceed under that
instruction; legacy V1 evidence and G00 branch protections are unchanged.


## Owner amendment — Dataset 01 long-context reasoning on Colab T4 (2026-12-21)

For the six-phase reasoning curriculum, use the dedicated `reasoning` profile:
8,192-token context, while retaining the selected V2 target dimensions
(6 layers, width 384, 6 heads, FFN 1024), frozen 4,096-token tokenizer, RoPE
base and other numerical architecture choices. This changes context capacity,
not parameter count. The 1,024-token `target` and 512-token `foundation`
profiles remain available for their existing checkpoint contracts.

**Owner runtime decision:** Dataset 01 model-weight training is to run on a
Google Colab NVIDIA T4, not as a CPU training exercise. CPU may still be used
for data integrity checks, unit tests and non-training preparation. T4 training
must use FP16-compatible execution, variable-length complete trajectories,
and an explicitly verified memory-efficient causal-attention backend. Do not
assume FlashAttention-2 works on T4: the upstream implementation currently
routes Turing GPUs such as T4 to a separate Turing implementation. PyTorch SDPA
must be tested with its selected fused backend on the actual T4; fail closed
rather than silently fall back to the quadratic math backend.

The verified complete Dataset 01 corpus has 2,384 complete trajectories and
fits the 8,192 context: mean 3,836.2 tokens, 95th percentile 4,698, 99th
percentile 5,295, maximum 6,650, using the frozen tokenizer and the complete
question plus all six phase headings and bodies. Training must not truncate
these trajectories. The source-document-held-out 320-record development split
is used for selection; the 400-record held-out test remains sealed until the
candidate and evaluation protocol are frozen.

This amendment supersedes the earlier "CPU first" training preference for
Dataset 01 only. It does not authorize purchased compute, alter accepted
checkpoint bytes, modify the Academy acceptance ledger, or claim model mastery.
