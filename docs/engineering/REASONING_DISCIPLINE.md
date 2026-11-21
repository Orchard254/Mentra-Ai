# Reasoning discipline for Mentra work

Derived from a session where user prompts repeatedly moved the work from linear
fixing to multi-angle reasoning. The shift produced measurable results: two wrong
theories were killed before implementation, and a mechanism-level pattern was
found that predicts fixes instead of guessing them.

## 1. Mechanism before intervention

Never ask "what should I train next?" before asking:
- Where does the information live (which layer, which basis, which token position)?
- What wins the decision right now — and is it the right thing?
- Which prior is active (template match, familiarity, false abstention,
  frequent-answer token)?

Concrete payoff: the role gap was "readout is broken" until measurement showed
the tied head reads taught identity at 0.983. That killed a layer-freezing plan
before a single weight was changed.

## 2. Falsify before confirming

A measurement that conveniently confirms a favourite theory is a reason to
check the measurement, not to write the mechanism. Two theories in this session
("basis misalignment", "per-noun memorisation") were each supported by a
plausible-looking number that came from measuring the wrong token position.

Rule: before acting on a measurement, ask "what result would prove this wrong?"
and check that first.

## 3. Generalize across cases before optimizing one

Collect all known failures and look for a shared shape before designing a fix
for any single one. Six failures shared: *the information is present, but a
learned prior wins at the decision point.* Every successful fix made the task
evidence the only reliable signal. That generalization predicted the next
experiment instead of requiring another round of trial and error.

## 4. Put yourself in the student's shoes

Trace the exact information path from input to target output:
- how the text tokenizes ( `"The"` ≠ `"The "` ),
- which position predicts which token,
- what the output head actually computes ( tied embedding dot product ),
- what competes in the full-vocabulary argmax.

This perspective caught both measurement artifacts above and revealed that the
unseen-noun failure is specific high-frequency answer tokens winning, not a
global common-noun direction.

## 5. Code is proof-of-concept, not proof-of-truth

A passing gate shows the intervention works, not that the explanation is right.
A wrong theory can pass a gate through a different route. Always design a
control that separates the proposed mechanism from a confound:
- minimal pair vs equal extra data volume,
- uncertainty-selected rehearsal vs equal-size random rehearsal,
- frequency crossing vs simply more role examples.

## 6. Diagnose regressions with a full battery

A narrowed exam can make a regression invisible. The full-skill battery
(`scripts/diagnose_checkpoint.py`) must run before and after every accepted
lesson. A skill dropping below its historical level is a coverage regression,
even if every exam in the training script passed.

## 7. Turn insight into reusable tools, not one-off scripts

Every solved mystery should leave behind an instrument:
- a diagnostic (full battery, prior measurement),
- a selector (uncertainty-guided rehearsal anchors),
- a pre-registered experiment with fixed gates,
- a documented theory including the disproved hypotheses.

That way the next lesson inherits the understanding rather than repeating the
investigation.

## 8. Preserve the negative record

Failed theories and rejected candidates are evidence. Keep them with their
numbers. They are what make the pattern visible in the first place.
