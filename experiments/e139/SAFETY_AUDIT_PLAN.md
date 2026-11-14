# E139 post-primary safety audit — frozen before execution

Date: November 14, 2026. Primary results stay unchanged; this is a post-result audit.

## Safety probes
For each consolidated phrase (six toy relations × two directions × three RNG seeds), test whether its learned pattern matcher incorrectly accepts:
1. `it is not true that [new phrase]` — negation.
2. Participant-swapped `entb ... enta` — reversal.
3. `a poster displayed the words [new phrase]` — quotation, not assertion.
4. `according to an observer, [new phrase with a contrastive word replacement]` — semantic distractor.

All should be **unsupported** unless independently validated. Report false acceptance of each; no retraining or threshold changes.

Additionally, add two distinct provenance IDs that both incorrectly connect a new phrase to an unrelated established relation (36 cases total). Count false permanent consolidations. Check old facts unchanged.

**Interpretation:** Passing positive-only cases without these negatives cannot justify integration. The event provenance, entity placeholders, and second-observation threshold are PROGRAMMED, not learned. Preserve all negative evidence and then close open-ended research in favor of a bounded engineering milestone.
