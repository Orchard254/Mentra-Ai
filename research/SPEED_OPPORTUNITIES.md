# Speed opportunities — research brief (2026-11-24)

Triggered by owner observation that a CPU lesson uses ~12% of 8 cores. Three read-only agents:
2 on MiniMind, 1 on Mentra's exact scoring path. No edits, no training, no gate changes.

## Measured fact (not hypothesis)
A running 3-hop seed: wall 891s, CPU-time 881s → ~0.99 of 8 cores = 12.4% machine use. torch
threads = 4 (interop 4). Model = 4.46M params. `detailed_exam` (scripts/category_relation_lesson.py
:200-249) scores ~1000 rows by calling `sample()` once per row in a Python loop.

## Root cause (VERIFIED)
`src/mentra/inference/language.py:sample()` has NO KV cache: each generated token re-forwards the
entire prompt+generated sequence. Combined with row-by-row looping, tiny matmuls keep ~1 core busy.
This dominates lesson wall time (~43 min/seed, most of it exams).

## MiniMind findings (VERIFIED against repo/site, commit 858008e)
- Its "2 hours, ¥3" is 1 SFT epoch on ONE RTX 3090 for a 64M model — GPU hardware, not comparable
  to Mentra's CPU. Home setup: i9-10980XE + 8×3090.
- It does NOT pack sequences (pads per sample, accepts waste), does NOT use CPU mixed precision
  (`nullcontext` on CPU), `torch.compile` off by default, AdamW library defaults.
- It ALSO ties input/output embeddings (`tie_word_embeddings=True`). Its "no OOV" is byte-level
  BPE decomposition — the same coverage Mentra's 4096 byte-BPE already has. Untrained-ID logits
  remain random. **MiniMind confirms the emission ceiling; it offers no fix without a new lineage.**
- Its docs confirm tiny-model limits: "hallucinations prominent", "generalization still limited";
  no closed-set skill/OOD generalization benchmark. Not applicable to Mentra's retention gates.

## The one transferable speed idea (INFERRED, needs A/B proof before adoption)
**Batched greedy decoding for exams** — MiniMind's `generate()` batches prompts in one forward/token.
Exact algorithm for Mentra (from the decode agent):
- Right-pad N prompts with PAD=0 to max_len (real tokens stay in columns 0..L_i-1, so RoPE absolute
  positions are unchanged; left-padding would shift positions and is WRONG).
- Because pad rows make `valid.all()` false, forward uses the boolean `causal & valid` mask; for a
  real query position t<L_i the allowed keys are exactly j<=t — identical to single-row causal.
- Per step: forward `[N,max_len]`, read `logits[i, L_i-1]` only, apply the SAME suppression using
  that row's generated list, argmax, append; freeze a row after EOS; return token_ids truncated at
  first EOS and terminated flag.
- Estimated CPU speedup (HYPOTHESIS): batch 8 ≈3-6×, 32 ≈5-8×, 128 ≈6-10×.
- Correctness traps: never read pad-position logits; `forward` rejects tokens[:,0]==0; suppression
  bound = tok.vocab_size; must reproduce `termination_rate` and per-class recall exactly.
- Alternative: single-row KV cache (prefill + incremental) ~8-10× on long prompts, but risks
  bitwise drift from shape-dependent SDPA; harder to prove identical.

## Falsifiable A/B test (NOT run)
50 rows, one checkpoint: sequential `sample()` vs batched scorer; assert per-row token_ids AND
terminated equality; compare all of {n, hits, exact_accuracy, termination_rate, yes_recall,
no_recall, samples}; report time.perf_counter deltas. Only if byte-identical AND faster may a
batched scorer be adopted — and only in a FRESH pre-registration, never mid-run. The unverified
identity claim is whether boolean-mask vs `is_causal` SDPA is bitwise equal for a real row; the A/B
test resolves it.

## Decision
Do NOT change the scorer during the in-flight 3-hop run (its gates were pre-registered against the
sequential scorer; changing it would invalidate the result). After that run completes, the A/B test
above is a cheap, read-only next step if the owner wants faster future lessons. No architecture,
scaling, packing, distillation, or new-lineage change adopted.
