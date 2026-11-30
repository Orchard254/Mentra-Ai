# Preregistered lesson — Mentra V1 character sequences (2026-11-30)

**Status:** preregistered before execution. Training-policy lesson from accepted `c91a3c2d…` or character-alpha experimental checkpoint; no architecture, tokenizer, gate or accepted-checkpoint change.

## 1. Objective

Teach Mentra to generate exact sequences of lowercase characters while preserving:

- Character identity — each character in the output matches the requested character
- Character order — characters appear in the requested positions
- Sequence length — output contains exactly the requested number of characters
- Repeated characters — repeated characters in the request are preserved in the output
- No omissions, substitutions, or extra characters

This builds directly on the completed character-alpha milestone (a-z generation). Mentra must now compose multiple characters in order, not merely generate individual characters.

## 2. Baseline (measured, not assumed)

- Character-alpha results: acquisition 1.0/104, transfer 1.0/104, consistency true, retention 0.9231 (missing 'c' and 's')
- Starting checkpoint: character-alpha trained checkpoint (`output/character-alpha-v1/real_alpha/seed-42/step-00001200.pt`)
- File SHA of accepted checkpoint: `9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`

## 3. Technical decision: character-sequence output units

**Question:** Can Mentra generate multi-character sequences using byte-level output?

**Answer:** Yes. Byte-level encoding maps each character to its byte token (ID = byte + 4). A sequence "abc" maps to byte tokens [ord('a')+4, ord('b')+4, ord('c')+4]. The output head predicts over byte tokens 4–259 + EOS only (BPE merge tokens masked). No architecture change needed.

**What changes:** Only sequence length increases (each character = 1 byte token). Context window of 64 characters is sufficient for all levels.

**What does NOT change:**
- ByteBPE tokenizer file and SHA
- Model architecture (LanguageModel, LanguageConfig)
- 4,096-token vocabulary
- Accepted checkpoint

## 4. Lesson scope

**Phase:** Character sequences (follows character-alpha a-z foundations)

**What Mentra learns:**
- Generate exact sequences of lowercase characters
- Preserve character identity, order, length, and repetitions
- Handle repeated characters, non-consecutive characters, longer sequences

**What is NOT tested in this lesson:**
- Word meaning, grammar, sentence construction (Phases 3–4)
- Independent sequence construction (instructions like "write the alphabet") — reproduction only
- Multi-byte UTF-8 characters
- Character sequences longer than 10 characters

## 5. Lesson design

### 5.1 Character-level encoding

All text encoded at byte level. Each document's `text` field has two lines:
- Line 1: instruction prompt (e.g., "Copy: ab")
- Line 2: expected answer (e.g., "ab")

During training with `answer_masked=True`, only line 2 tokens are supervised. Line 1 (instruction) is masked in loss. During evaluation, only line 1 is provided as prompt.

### 5.2 Training examples by level

**Level 1 — Two-character sequences (10 rows):**
```
Copy: ab → ab
Copy: xy → xy
Copy: cd → cd
Copy: op → op
Copy: ij → ij
Copy: qr → qr
Copy: st → st
Copy: uv → uv
Copy: wx → wx
Copy: yz → yz
```

**Level 2 — Three-character sequences (10 rows):**
```
Copy: abc → abc
Copy: xyz → xyz
Copy: def → def
Copy: hij → hij
Copy: klm → klm
Copy: nop → nop
Copy: qrs → qrs
Copy: tuv → tuv
Copy: wxy → wxy
Copy: zab → zab
```

**Level 3 — Repeated characters (10 rows):**
```
Copy: aab → aab
Copy: xxz → xxz
Copy: mmn → mmn
Copy: pqp → pqp
Copy: rrt → rrt
Copy: vvv → vvv
Copy: yya → yya
Copy: zzb → zzb
Copy: ccc → ccc
Copy: ddd → ddd
```

**Level 4 — Non-consecutive characters (10 rows):**
```
Copy: bdf → bdf
Copy: hjl → hjl
Copy: npr → npr
Copy: tux → tux
Copy: aei → aei
Copy: ouo → ouo
Copy: wqk → wqk
Copy: nmz → nmz
Copy: ygk → ygk
Copy: zpr → zpr
```

**Level 5 — Longer sequences (10 rows):**
```
Copy: abcdef → abcdef
Copy: xzyabc → xzyabc
Copy: lmnop → lmnop
Copy: rstuv → rstuv
Copy: wxyzw → wxyzw
Copy: ababa → ababa
Copy: cdcdc → cdcdc
Copy: efgef → efgef
Copy: hijih → hijih
Copy: klmkl → klmkl
```

**Total training examples: 50 rows**

### 5.3 Held-out (development) examples

Held-out examples test transfer — sequences NOT encountered during training, using templates not seen in training:

**Held-out two-character sequences (10 rows):**
```
Copy: gh → gh
Copy: kl → kl
Copy: pq → pq
Copy: rs → rs
Copy: tu → tu
Copy: vw → vw
Copy: ba → ba   (reverse of training ab)
Copy: dc → dc   (reverse of training cd)
Copy: ff → ff   (same-char pair not in training)
Copy: gg → gg   (same-char pair not in training)
```

**Held-out three-character sequences (10 rows):**
```
Copy: ghi → ghi
Copy: jkl → jkl
Copy: mno → mno
Copy: pqr → pqr
Copy: stu → stu
Copy: vwx → vwx
Copy: cba → cba   (reverse of training abc)
Copy: fed → fed   (reverse of training def)
Copy: ihg → ihg   (reverse of training hij)
Copy: lkj → lkj   (reverse of training klm)
```

**Held-out repeated characters (10 rows):**
```
Copy: aa → aa
Copy: bb → bb
Copy: cc → cc
Copy: dd → dd
Copy: ee → ee
Copy: ff → ff
Copy: gg → gg
Copy: hh → hh
Copy: ii → ii
Copy: jj → jj
```

**Held-out longer sequences (10 rows):**
```
Copy: mnopq → mnopq
Copy: rstuvw → rstuvw
Copy: wxyzab → wxyzab
Copy: ababab → ababab
Copy: cdcdcd → cdcdcd
Copy: efefef → efefef
Copy: ghghgh → ghghgh
Copy: ijijij → ijijij
Copy: klklkl → klklkl
Copy: mnopqr → mnopqr
```

**Prompt transfer (unseen instruction templates):**

In addition to `Copy: {seq}` templates used in training, the development set includes unseen instruction phrasings tested against multiple sequences each:

```
Produce: gh → gh
Produce: kl → kl
Produce: pq → pq
Produce: rs → rs

Output: def → def
Output: hij → hij
Output: klm → klm
Output: nop → nop

Spell: pqp → pqp
Spell: rrt → rrt
Spell: vvv → vvv
Spell: yya → yya

Write the sequence: uvw → uvw
Write the sequence: ijk → ijk
Write the sequence: opq → opq
Write the sequence: rst → rst

Generate: qrs → qrs
Generate: tuv → tuv
Generate: wxy → wxy
Generate: zab → zab
```

These 20 prompt-transfer examples (4 sequences × 5 unseen templates) are evaluated alongside the 40 held-out sequence examples. A character-sequence capability is only established if Mentra can generate sequences regardless of instruction phrasing.

**Total development examples: 40 sequence rows + 20 prompt-transfer rows = 60 rows**

### 5.4 Memorization control

A matched control arm uses the same 50 training documents with length-matched derangement of answers:
- Each prompt receives an incorrect answer of the same length
- No prompt retains its correct answer
- Output-length distribution identical across arms

Example:
- Training: `Copy: abc` → `abc`
- Control: `Copy: abc` → `def` (same length, wrong answer)

This tests whether the model learns sequence generation rules or memorizes input→output pairs.

### 5.5 Document format

Each document follows the standard Mentra document schema:
```json
{
  "id": "char-seq-train-ab-000",
  "text": "Copy: ab\nab",
  "answer_prefix": "",
  "approved": true,
  "license": "owner-authorized",
  "consent": "Owner-authorized original character exercises 2026-11-30.",
  "provenance": "mentra-v1-character-sequences",
  "sha256": "<hash of text>",
  "language": "en",
  "stage": "letters",
  "family": "char:seq:ab:train",
  "family_id": "char:seq:ab",
  "template_family": "character-sequences:train",
  "split": "train",
  "version": "1.0.0",
  "storage_location": "datasets/curricula/character_sequences/train.jsonl"
}
```

**Stage:** `letters`
**Split assignment:** Training → `train`; held-out → `development`; no sealed set

## 6. Training configuration

### 6.1 Model
- Profile: `foundation` (4,458,752 parameters, 512 context, 4 layers, 256 d_model)
- Tokenizer: frozen ByteBPE, 4,096 tokens (byte-level encoding path)
- Starting weights: **verified character-alpha experimental checkpoint** (`output/character-alpha-v1/real_alpha/seed-42/step-00001200.pt`), not the accepted `c91a3c2d…` checkpoint directly
- Parent checkpoint verified: lineage traces back to accepted `c91a3c2d…` via verified checkpoint lineage check

### 6.2 Optimizer
- AdamW, learning rate 3e-4, betas (.9, .95), weight decay .1, clip 1.0
- Warmup: 2% of total steps
- Final LR ratio: 0.1 (cosine decay)
- Sequence length: 64 (character sequences are short)
- Batch size: 8
- Total steps: 1,200
- Eval every: 100 steps
- Answer-masked: True (supervise only the answer, not the prompt)

### 6.3 Rehearsal
- `replay_ids` = character-alpha training IDs (all 104 rows) — character-alpha rehearsal included to protect character-generation capability during sequence training
- The character-alpha experimental checkpoint is the parent
- Development rows used for evaluation only (not training)

### 6.4 Random seeds
- Seed: 42 (locked by LanguageOptions baseline)
- Multiple repetitions with same seed establish reproducibility, not independent-seed generalization

### 6.5 Hardware
- CPU only
- Estimated: ~1,200 steps × 8 batch × 64 seq ≈ 614,400 token presentations
- Runtime budget: 600 seconds per run (10 minutes)

## 7. Evaluation protocol

### 7.1 Metrics

For each run and arm:

1. **Exact-match accuracy:** Is the entire output correct?
2. **Order accuracy:** Are characters in the requested positions?
3. **Length accuracy:** Does output contain exactly the requested number of characters?
4. **Repetition accuracy:** Are repeated characters preserved?
5. **Sequence transfer:** Can Mentra reproduce character sequences not encountered during training? Uses held-out sequences under the familiar `Copy:` instruction.
6. **Prompt transfer:** Can Mentra respond to unseen instruction phrasings? Uses familiar sequence patterns under unfamiliar instructions (Produce, Output, Spell, Write the sequence, Generate). Reported separately from sequence transfer — no combining scores.
7. **Character retention:** After sequence training, can Mentra still generate all 26 lowercase characters? Evaluates against character-alpha training and development rows to detect regression.

### 7.2 Per-example tracking

Track every (sequence, template) pair individually — no aggregation that hides failures:
- Per-sequence: does every template pass?
- Per-template: does every sequence pass?
- Report all failing examples explicitly

### 7.3 Acceptance criteria

Per run:
- Exact-match accuracy ≥ 0.90 on training sequences
- Exact-match accuracy ≥ 0.90 on held-out sequences (sequence transfer)
- Exact-match accuracy ≥ 0.90 on prompt-transfer sequences (unseen instruction templates)
- Order accuracy ≥ 0.90 (characters in correct positions)
- Length accuracy ≥ 0.95 (exact output length)
- Repetition accuracy ≥ 0.90 (repeated chars preserved)
- Real arm transfer > control arm transfer by ≥ 0.20
- Character retention ≥ 0.90 — each individual lowercase character passes its own evaluation gate (0.90 per character) AND aggregate accuracy ≥ 0.90 across all retention rows (character-alpha train+development rows)

Line gate: all criteria must pass for the lesson to advance to character-sequence construction.

### 7.4 What is NOT measured in this lesson
- Independent sequence construction (instructions like "write the alphabet") — reproduction only
- Word formation (Phases 3–4)
- Sentence generation (Phases 4–5)
- Character sequences longer than 10 characters
- Multi-seed statistical significance

### 7.5 Character retention requirement

After sequence training, Mentra must still generate all 26 lowercase characters at ≥ 0.90 accuracy using character-alpha training and development rows (130 rows: 104 training + 26 retention). Each character must individually pass its evaluation gate:

- **Per-character gate:** each character must achieve ≥ 0.90 accuracy on its retention examples. Report every character and example that fails.
- **Overall retention gate:** aggregate accuracy ≥ 0.90 across all retention rows (character-alpha training + development rows).
- **Weak-character requirement:** characters `c` and `s` (which failed in character-alpha retention) must each pass their per-character gate.

If character generation degrades (regression), the sequence lesson fails regardless of sequence accuracy. This protects previously acquired capability from being lost during new training.

**Retention weaknesses carried forward:** characters `c` and `s` failed in character-alpha retention (0.9231 overall, missing `c` and `s`). These require special attention — they must pass after sequence training.

## 8. Preregistered gates

Per run:
- Training exact-match ≥ 0.90
- Held-out transfer exact-match ≥ 0.90
- Order accuracy ≥ 0.90
- Length accuracy ≥ 0.95
- Repetition accuracy ≥ 0.90
- Real arm > control arm transfer by ≥ 0.20
- Character retention ≥ 0.90 overall AND per-character: every one of the 26 lowercase characters passes its individual evaluation gate (≥ 0.90 per character)

Line gate: all criteria must pass. No promotion to accepted ledger. No checkpoint overwrite.

## 9. Execution plan

1. Create dataset: `datasets/curricula/character_sequences/` with train.jsonl and development.jsonl
2. Validate dataset with `validate_documents()` and focused tests
3. Train from verified character-alpha experimental checkpoint (`output/character-alpha-v1/real_alpha/seed-42/step-00001200.pt`)
4. Evaluate: acquisition, transfer, order, length, repetition, control comparison, character retention (all 26 lowercase characters after training)
5. Record results without promoting
6. Advance to character-sequence construction only if all gates pass

## 10. Honest limits

- This lesson tests sequence **reproduction** (target sequence present in prompt). Independent sequence construction (target not present) is a separate subsequent gate.
- Repetition accuracy requires the model to emit duplicate characters correctly — this tests whether the model can emit the same character token multiple times.
- Byte-level encoding increases sequence length proportionally (each character = 1 token).
- The model has not been trained on sequence generation before — whether it can learn sequence structure is an empirical question.
- No word meaning is introduced. Composition is tested at the character-sequence level only.

## 11. Approval required

This lesson design requires owner approval before:
- Dataset creation
- Training script implementation or reuse
- Training execution
- Checkpoint creation

No training, no checkpoint change, no architecture change until approved.
