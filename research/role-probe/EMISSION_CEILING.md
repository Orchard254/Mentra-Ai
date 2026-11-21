# Emission ceiling — decisive results (2026-11-21)

## Byte-decomposition experiment — REJECTED
`V2/comprehension/byte-decomposition`, weights `2d12f91c…`, checkpoint
`output/byte-decomposition/step-00003500.pt`. Ledger `rejected`:
`development_did_not_improve`, `academy_task_qualification_failed`.
- role_novel **0.8625** (240), all guards ≥0.966, termination 1.0, retention +0.046.
- Supervised ALL 3600 unfamiliar-noun role answers as single-byte token sequences
  (IDs 4–259, round-trip verified) via a runtime wrapper on answer_windows — no
  new params, no fingerprint change. It did NOT break the 85–88% plateau.

## Six data/method arms, all REJECTED, all 63–88%
frequency-crossed 63%, novel-token 85%, syllable-contrast 86% (invalid — leak),
wide-syllables 88%, scaffold 88%, byte-decomposition 86%. From a 15% baseline.
Every label/curriculum/composition intervention has now been tried and plateaued.

## Constrained-decoding probe (read-only, accepted student)
Forced decoding to passage tokens only (plus answer scaffolding), turning novel-noun
emission into the closed-set problem the model solves elsewhere (word classes 1.00).
- normal role_novel (composed syllables): 0.500; passage-constrained: 0.467.
- Failure samples: `The medo.`→`The mThe mThe mcat.`, `The bunu.`→`The bundog.`,
  `The moso.`→`The mo .`, `The giro.`→`The o .`.
- **Constrained decoding does not help.** When forced to use passage tokens, the model
  still cannot compose the multi-byte noun — it emits garbled byte fragments. So the
  failure is not merely "prior masks a correct token": the model cannot reliably
  reproduce an unseen multi-token byte sequence even when only those bytes are allowed.

## Refined mechanism (consistent with all evidence)
The student is **output-vocabulary-bound** (VOCAB_GENERALIZATION_MAP.md): it binds
unseen tokens in context (word classes 1.00, novel-subject facts 1.00) but cannot emit
an unseen multi-byte token string under greedy decoding. Byte-decomposition trained
the single-byte path directly and still plateaued at ~86%; constrained decoding shows
the composition itself fails. This is a genuine emission/composition limit of the
fixed 4-layer tied-head student, not a data-coverage or prior-only problem.

## Adversarial review correction (important scope note)
An adversarial agent (ses_e01dfbf48) found H2: the "85% role_novel" figures were on
TRAINED candidates using composed CV-syllable nouns ("medo","bunu") whose SYLLABLES
were in training — so ~half of each exam's 240 rows are easy (frequent-patient answers),
and net novel-emission ≈ 2×acc−1 (~0.70 at best). On the ACCEPTED parent, the official
exam gives 0/120 on those same composed agent questions. So the composed-syllable arms
demonstrate memorization of trained syllables, NOT true novel-token generalization.
Natural novel nouns score 0/8 through the official exam even for the byte-decomposition
candidate (which "solved" composed syllables at 86%) — confirming no transfer. The
ceiling direction is SOUND; the composed-syllable numbers overstate generalization but
do not understate the ceiling (natural words are strictly worse). Adversarial agent
also noted the scratch capacity test's train accuracy was only 0.30-0.40 (undertrained,
inconclusive) — that test must reach train ≥0.95 before its verdict is usable.

## Independent verification (load-bearing, official exam path)
Re-ran 8 NATURAL novel answer nouns (narwhal, okapi, walrus, lemur, chameleon,
armadillo, capybara, porcupine) through the official `exam()` (avoids the historical
tokenization bug): **0/8 = 0.00**, all frequent-token substitutions (narwhal→nurse,
capybara→captain, porcupine→pilot, walrus→wanjuma). So the ceiling is NOT a composed-
CV-syllable artifact of novel_token_roles.py — it holds for natural English novel words
measured with the correct exam path. This is the load-bearing fact for the architecture
decision. An adversarial agent is separately attacking this conclusion (ses_e01dfbf48).

## Decision
Data/method interventions are exhausted. Per the owner's research map and full
authorization, the next justified step is a MECHANISM change to the emission pathway
rather than another curriculum arm. Candidates (each needs its own pre-registration,
fixed gates, and acceptance that it is a new lineage branch if checkpoint shape
changes):
- untie the output head from the embedding and train a dedicated output projection
  (allows output vocabulary to be shaped independently of input encoding);
- a copy/pointer read path that emits the attended source token directly;
- expansion to the target 6×6 profile (new lineage — highest cost, explicit
  owner-authorized tradeoff).

No such mechanism has been implemented. Accepted student `98cec6c3…` is intact;
all negative results preserved. This document records the ceiling honestly — it does
not claim a breakthrough.
