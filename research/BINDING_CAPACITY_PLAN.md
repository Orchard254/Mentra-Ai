# Pre-registered: binding capacity test (2026-11-26, NOT RUN)

Status: **design**, read-only scratch training on the frozen base with a tiny fixed vocabulary.

## Why this first
Three interventions failed: more/better data (binding 0.5042), a frozen readout (train 0.495),
a tethered format (0.4375). Before another curriculum design, separate two explanations:
- **H-capacity:** the ~2M-parameter base cannot represent subject→chain binding at all under the
  current optimizer/data regime (then more formats are futile; a learning-mechanism change needed).
- **H-generalization:** it can fit binding but cannot generalize to new strings (then the problem
  is the train/held split, not representation).

## Design (cheapest decisive test)
- Train the frozen accepted base on a **tiny fixed** binding set: 2 subjects, 2 chains, a few
  phrasings, repeated many times (a memorization-friendly regime).
- Measure accuracy on (a) the exact training rows and (b) fresh rows with the same strings.
- Both low → H-capacity (the student cannot even memorize the binding relation).
- Train high, fresh low → H-generalization (representation exists but does not transfer).
- Both high → the earlier failures were a data-design problem; revisit with that evidence.

## Controls / interpretation
The base's `load()` and SHA are unchanged; train a copy in scratch, never promote. No gate change;
this is a diagnostic, not an acceptance run. Report exact counts, per-class recall, and the two
conditions separately. Cost: minutes on CPU.

## Decision rule
Choose the next research direction from this result, not from preference. If H-capacity, document a
learning-mechanism change (e.g. auxiliary binding objective or meta-learning) with rationale and
fixed gates. If H-generalization, a fresh-string curriculum with stronger inductive bias. If both
high, the earlier data designs were at fault and can be corrected specifically.
