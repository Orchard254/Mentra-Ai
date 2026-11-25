# Design future-proofing — recurring bug classes and deliberate decisions (2026-11-25)

Owner direction: do not patch a design just because it works now; consider what breaks later and
reduce revisits. Cognigraph safety check on the candidate core files returned
`safe_to_continue: false` (13 structural dependencies, affected test `tests/unit/test_language_training.py`).
**Decision: no change to `src/mentra/training/language.py` or the canonical scorer.**

## Recurring bug taxonomy (all hit in this session)
| Symptom | Patch used | Root cause | Future-safe fix |
|---|---|---|---|
| `missing or duplicated current lesson sources` | unique `ctrl-` ID prefixes | positional IDs from different generators collide | namespace IDs by generator in the generator, once |
| ledger path not found on Linux | `FileNotFoundError` fallback in one script | ledger digest covers a Windows-absolute path | resolve parent from checkpoint + explicit SHA, not ledger path |
| `refusing to overwrite immutable checkpoint` | new output dir | reused output dir across runs | make run dir a function of (lesson, seed, code hash) |
| novel-label probe scored ~0.60 | **retracted** numbers | 2-fact prompt, inconsistent triples | validate prompt against the trained format before scoring |
| three-hop retention 0.744 | add three-hop rehearsal rows | rehearsal/guard coverage contract violated | check full skill inventory in both sets before running |
| fixed-vocab novel-label lesson 0.47 | none — negative recorded | memorization of fixed label strings | split by the right unit, not more of the same data |

Every patch fixed one instance; the class recurred because **lesson harness logic is duplicated per
script** and nothing validates the contract before an expensive run.

## Deliberate scope decision
- Do **not** retrofit all lesson scripts with a shared helper now: ~15 scripts call
  `consolidate_lessons.read_jsonl` (cognigraph call graph); a bulk change would itself create a
  future bug and an unrecoverable review burden (owner Rule 3).
- Do **not** add more validation to `train()`: it already checks ID uniqueness, dev leakage,
  tokenizer round-trip and continuation rules. Adding lesson-specific policy there would couple the
  core trainer to curriculum details and risk the affected test (Rule 5: understand blast radius).
- Instead: new lesson work gets one **additive** preflight check in the lesson harness layer, used
  explicitly by that lesson. It is a *static* check (IDs, balance, disjointness, coverage, fresh run
  dir) before any CPU spend. Old scripts stay untouched; no migration needed.

## Future-proofing the next (fresh-label) design before coding it
1. **Tokenizer unit**: generate labels only from trained byte/merge tokens. Held *merge* tokens have
   untrained embeddings and break content-addressed methods (working rules §3); held *byte* tokens
   are trained. Never let "novel" mean "untrained embedding".
2. **Determinism**: derive every label from a fixed generator seed so a sealed exam is reproducible
   across training seeds; otherwise cross-seed comparison is confounded again.
3. **Fixed length**: hold string length constant so a length prior cannot explain success.
4. **Disjointness + frequency bound**: train and exam string sets disjoint; each string appears in
   only a few examples (otherwise this is the fixed-pool memoization failure again).
5. **Coverage contract**: full accepted-skill rehearsal AND guard exams, with `diagnose_checkpoint
   --compare` after the run (TRAINING_METHODOLOGY §1).
6. **Never change the scorer mid-evaluation** (cognigraph #1142); gates are pre-registered against
   the sequential scorer.
7. **Decide from the availability probe first**: if equality information is present at the final
   layer but behavior says "no", fresh-label data is the wrong intervention — the decision path
   needs work (a separate readout), not more drilling.

## Cross-domain reading of the current failure
- **Pedagogy**: the student learned superfamily names as sight words; it never learned decoding of
  an arbitrary string pair. More sight-word drills cannot teach decoding.
- **Chemistry**: a catalyst does not supply the reactants; fresh-label data cannot help if the
  equality information never reaches the decision site.
- **Physics**: lift comes from structure, not power — more steps/data cannot fix a missing
  comparison structure.
- **Biology (tRNA)**: the verified readout is an adapter that reads a token where it is bound and
  writes it where needed. That is a *structure* for using context, not a lookup; if the probe shows
  availability (H1), the next step is to extend that structure to the equality decision, not to
  drill more labels.

## Decision
Run the pre-registered availability probe (already in flight) and let it choose between H0/H1.
Do not implement the fresh-label lesson until that result exists. Do not widen gates or promote.
