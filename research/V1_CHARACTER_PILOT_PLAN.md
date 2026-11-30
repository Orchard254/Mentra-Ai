# Preregistered pilot — Mentra V1 character foundations and composition (2026-11-30)

**Status:** preregistered before execution. Training-policy pilot from accepted `c91a3c2d…`;
no architecture, tokenizer, gate or accepted-checkpoint change.

## 1. Objective

Establish whether Mentra can learn to reproduce and compose character sequences, then
demonstrate that this knowledge transfers to character combinations it has never
been shown as complete units.

This pilot tests Phases 1 (character foundations) and 2 (character composition) of the
four-phase V1 training plan. It does NOT introduce word meaning, grammar or sentences.

## 2. Baseline (measured, not assumed)

- Character assessment (read-only, `c91a3c2d…`): 0.000 across all five capabilities
  (26 lowercase, 26 uppercase, 8 copy strings, 8 root+suffix, 4 meaning-conditioned).
  See `research/CHARACTER_ASSESSMENT_RESULT.md` and
  `research/CHARACTER_ASSESSMENT_EVAL_RESULTS.json`.
- Word-formation baseline (read-only): comprehension 0.404 sealed, generation 0.000.
  See `research/WORD_FORMATION_BASELINE_RESULT.md`.
- Accepted checkpoint: `c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990`
  (file SHA `9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`).

## 3. Technical decision: character-level output units

**Question:** Can the existing ByteBPE tokenizer expose individual characters as
input/output units without replacing the tokenizer or changing the architecture?

**Answer: Yes.** No tokenizer or architecture change is required.

**Evidence:**

ByteBPE has 4,096 tokens: 4 specials (PAD=0, BOS=1, EOS=2, DOCSEP=3) + 256 byte
tokens (IDs 4–259, where token ID = byte + 4) + 3,836 BPE merge tokens (IDs 260–4095).

For ASCII characters, each character is one byte, so each maps to exactly one byte
token. The vocabulary entry for token `b + 4` is `bytes([b])`. Decoding token
`b + 4` yields the single byte `b`. This gives a complete byte-level encode/decode
path:

- **Byte-level encode:** `token_id = ord(char) + 4` for each ASCII character.
- **Byte-level decode:** `char = chr(token_id - 4)` for tokens 4–259.

The model's output head predicts over all 4,096 tokens. For character-level
generation, we restrict predictions to byte tokens 4–259 (and specials BOS/EOS).
The model already has embeddings for these tokens — they are part of the frozen
vocabulary. No new parameters, no new layers, no tokenizer replacement.

**What changes:** Only the encoding path. Instead of using `tokenizer.encode(text)`
(which applies BPE merges), the pilot uses byte-level encoding:
`[ord(c) + 4 for c in text]`. The model, optimizer, checkpoint format and
evaluation harness remain unchanged.

**What does NOT change:**
- The ByteBPE tokenizer file and its SHA (`fd7a416b…` — verified at runtime).
- The model architecture (`LanguageModel`, `LanguageConfig`).
- The 4,096-token vocabulary.
- The accepted checkpoint.

## 4. Pilot scope

**Phases tested:** 1 (character foundations) + 2 (character composition).

**What Mentra learns:**
- Reproduce individual ASCII characters (lowercase, uppercase, space, punctuation).
- Reproduce short character sequences (2–5 characters).
- Reproduce longer character sequences (6–10 characters).
- Compose unseen character combinations from learned character knowledge.

**What is NOT tested in this pilot:**
- Word meaning, grammar, sentence construction (Phases 3–4).
- Multi-byte UTF-8 characters (deferred to a later phase).
- Retention of prior word-formation skills (no prior lesson has been run; the
  accepted checkpoint is the parent).

## 5. Dataset design

### 5.1 Character-level encoding

All text is encoded at byte level. Each document's `text` field contains the
prompt and expected answer. The answer is supervised using the answer-masked
objective (`answer_masked=True`), consistent with the word-formation lesson.

### 5.2 Training examples (Phase 1: character foundations)

**Lowercase letters (26):** For each letter `c` in `abcdefghijklmnopqrstuvwxyz`:
```
Write the letter {c}.
{c}.
```

**Uppercase letters (26):** For each letter `C` in `ABCDEFGHIJKLMNOPQRSTUVWXYZ`:
```
Write the letter {C}.
{C}.
```

**Space and punctuation (6):** space, period, comma, colon, question mark, exclamation:
```
Write the character {char}.
{char}.
```

**Total Phase 1 training examples:** 58 (26 + 26 + 6).

### 5.3 Training examples (Phase 2: character composition)

**Short sequences (2–3 characters):** 40 sequences of length 2–3 from the
lowercase alphabet, including both common (`ab`, `the`) and uncommon (`xz`, `qk`)
combinations. Each:
```
Copy: {seq}
{seq}.
```

**Medium sequences (4–5 characters):** 30 sequences of length 4–5, including
common words (`hello`, `world`) and invented strings (`xqzm`, `kptv`).

**Long sequences (6–10 characters):** 20 sequences of length 6–10, including
common words (`teacher`, `building`) and invented strings (`xqzmwk`, `kptvbn`).

**Total Phase 2 training examples:** 90 (40 + 30 + 20).

**Combined training set:** 148 documents (58 + 90).

### 5.4 Held-out (development) examples

For each training category, generate held-out examples that test transfer:

**Held-out short sequences:** 10 two-letter sequences not in training (e.g., `zy`,
`hr`, `ts`). These test transfer to unseen letter combinations, not to
unseen single characters (all 26 lowercase and 26 uppercase are in training).

**Held-out short sequences (2–3 chars):** 20 sequences not in training, including
both common and invented strings. Test whether character knowledge transfers to
new combinations.

**Held-out medium sequences (4–5 chars):** 15 sequences not in training.

**Held-out long sequences (6–10 chars):** 10 sequences not in training.

**Total development examples:** 55.

### 5.5 Memorization control

A matched control arm uses the same 148 training documents but with the answer
swapped: each prompt maps to a different character/sequence than the one it
requests. For example:

- Training: `Write the letter a.` → `a.`
- Control: `Write the letter a.` → `z.` (random mapping)

This tests whether the model learns the character-generation rule or merely
memorizes input→output pairs. If the control arm achieves similar accuracy on
held-out examples, the model is memorizing, not composing.

### 5.6 Document format

Each document follows the standard Mentra document schema:

```json
{
  "id": "char-train-lower-a",
  "text": "Write the letter a.\na.",
  "answer_prefix": "",
  "approved": true,
  "license": "owner-authorized",
  "consent": "Owner-authorized original character exercises 2026-11-30.",
  "provenance": "mentra-v1-character-pilot",
  "sha256": "<hash of text>",
  "language": "en",
  "stage": "letters",
  "family": "char:lower:a:train",
  "family_id": "char:lower:a",
  "template_family": "char:lower:train",
  "split": "train",
  "version": "1.0.0",
  "storage_location": "datasets/curricula/character_pilot/train.jsonl"
}
```

**Stage:** `letters` (the first stage in `STAGES = ("letters", "sentences", "stories", "paragraphs")`).

**Split assignment:** Training examples → `train`; held-out examples → `development`;
no sealed set in this pilot (sealed deferred until the curriculum is finalized).

## 6. Training configuration

### 6.1 Model

- Profile: `foundation` (4,458,752 parameters, 512 context, 4 layers, 256 d_model).
- Tokenizer: frozen ByteBPE, 4,096 tokens (byte-level encoding path).
  Tokenizer file SHA-256: `fd7a416bbdeec0f48daf3fcd79182ee066c92808ff92535737dd078c3dd8c534`.
- Starting weights: accepted `c91a3c2d…` checkpoint.

### 6.2 Optimizer

- AdamW, learning rate 3e-4, betas (.9, .95), weight decay .1, clip 1.0.
- Warmup: 2% of total steps.
- Final LR ratio: 0.1 (cosine decay).
- Sequence length: 64 (character-level sequences are short).
- Batch size: 8.
- Total steps: 1,200.
- Eval every: 100 steps.
- Answer-masked: True (supervise only the answer, not the prompt).

### 6.3 Rehearsal

- No prior lesson has been run, so `replay_ids = ()`.
- The accepted checkpoint is the parent; no 15% rehearsal from prior lessons.
- Development rows are used for retention measurement only (not training).

### 6.4 Random seeds

The locked optimizer baseline (LanguageOptions) requires seed=42. All runs use
seed=42. "Multiple seeds" cannot be achieved through the optimizer seed.
Instead, reproducibility is achieved by running the experiment multiple times
with the same seed and verifying consistent results. The three planned seeds
(42, 1337, 2024) are not achievable without modifying the locked baseline,
which requires a documented amendment.

Revised plan: run the experiment 3 times with seed=42, varying only the control
arm (swapped answers). Report consistency across the 3 runs.

### 6.5 Hardware

- CPU only (no GPU authorized).
- Estimated: ~1,200 steps × 8 batch × 64 seq ≈ 614,400 token presentations per seed.
- Runtime budget: 600 seconds per seed (10 minutes).

## 7. Evaluation protocol

### 7.1 Metrics

For each seed and arm, measure:

1. **Character reproduction (recall):** exact match on training examples.
   - Lowercase letters, uppercase letters, punctuation, space.
   - Short, medium, long sequences from training.

2. **Character composition (transfer):** exact match on held-out (development) examples.
   - Held-out single characters.
   - Held-out short, medium, long sequences.

3. **Memorization control comparison:** compare real arm vs control arm on held-out
   examples. The real arm should outperform the control arm on transfer examples
   if genuine composition is occurring.

### 7.2 Acceptance criteria

Per seed:
- Training reproduction ≥ 0.90 (recall).
- Held-out transfer ≥ 0.70 (composition).
- Real arm transfer > control arm transfer by ≥ 0.20 (composition > memorization).

Line gate: ≥ 2/3 seeds pass all three criteria.

### 7.3 Retention

Since no prior lesson has been run, retention is measured as:
- The model's pre-training character assessment scores (0.000 baseline).
- Post-training character assessment scores (should improve on training categories).
- No regression on word-formation comprehension (not applicable — no word-formation
  lesson has been run; the accepted checkpoint's scores are the floor).

### 7.4 What is NOT measured in this pilot

- Word-formation comprehension/generation (no word-formation training).
- Sentence construction (Phase 4).
- Independent word construction: this pilot tests character reproduction and
  copying. The target sequence IS present in the prompt (e.g., "Copy: xzq").
  This establishes whether Mentra can reproduce unfamiliar character sequences,
  NOT whether it can independently construct an unfamiliar word from learned
  character relationships. Independent construction is a separate subsequent gate.
- Multi-seed statistical significance: LanguageOptions locks seed=42. Repeated
  runs with seed=42 establish reproducibility, not independent-seed
  generalization. The 2/3 acceptance gate reflects run-to-run consistency,
  not cross-seed robustness.

## 8. Preregistered gates (declared before running)

Per seed:
- Training reproduction ≥ 0.90.
- Held-out transfer ≥ 0.70.
- Real arm > control arm by ≥ 0.20 on transfer.

Line gate: ≥ 2/3 seeds pass.

No promotion to the accepted ledger. No checkpoint overwrite. `c91a3c2d…` frozen
on any failure. Results recorded as research artifacts only.

## 9. Execution plan

1. Create dataset: `datasets/curricula/character_pilot/` with train.jsonl and development.jsonl.
2. Validate dataset with `validate_documents()` and focused tests.
3. Implement byte-level encoding path (bypass BPE merges) in a training script.
4. Run read-only baseline on the character pilot (measure pre-training scores).
5. Run 3 seeds × 2 arms (6 runs total).
6. Evaluate and record results.
7. Report without promoting.

## 10. Honest limits

- This pilot tests character reproduction and copying. The target sequence is
  present in the prompt. It does NOT establish independent word construction
  from learned character relationships. That is a separate subsequent gate.
- Repeated runs use seed=42 (locked by LanguageOptions). They establish
  reproducibility, not independent-seed generalization.
- Character-level training can still memorize. The memorization control is the
  primary safeguard, not the prediction unit size.
- Byte-level encoding increases sequence length (each character = 1 token instead
  of 1 BPE token). This may limit context window usage for longer sequences.
- The model has not been trained on character-level objectives before. Whether it
  can learn them is an empirical question, not a guarantee.
- No word meaning is introduced. Composition is tested at the character level only.
- The accepted checkpoint's existing capabilities (word-formation comprehension,
  category/two-hop/three-hop exams) must not regress. This is verified by
  re-running the relevant assessments post-training.

## 11. Approval required

This pilot design requires owner approval before any of the following:
- Dataset creation.
- Training script implementation.
- Training execution.
- Checkpoint creation.

No training, no checkpoint change, no architecture change until approved.