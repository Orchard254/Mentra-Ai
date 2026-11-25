# In-context relation acquisition + compositional query — FALSIFIED (2026-11-25)

Status: **negative result**, with a corrected harness. Pre-registered in
`IN_CONTEXT_COMPOSITION_PLAN.md` (`5b15182e`), run read-only on frozen `c91a3c2d…`.

## Harness correction (Rule 4 — important)
The first version of this probe used **two** facts and arbitrary label pairings. It scored ~0.60
and was initially recorded here as a compositional failure. That version was **invalid**: the
accepted three-hop lesson uses a **three**-fact chain (`a is young b; b is a c; c is in s group`),
and arbitrary pairings produced factually inconsistent chains. A method sanity check on genuine
accepted rows scored **40/40**, confirming `sample()` itself is sound. The invalid numbers are
**retracted**; the corrected results below supersede them. All gates were pre-registered and are
unchanged.

## Corrected method
Exact trained 3-fact format, with consistent triples:
- real control: `(b, c, animal)` from `PARENT_CATEGORY_MAP` + `SUPERFAMILY`
- novel: 6 consistent novel triples (`wren→glide→aerial`, `thorn→drift→damp`, …) with labels
  absent from the curriculum.
3 seeds × 6 nonce entities × (yes / no / null) = 54 rows per condition. Greedy `sample()`,
≤10 new tokens. Script: `composition_clean.py` (scratch).

## Corrected result (fixed gates from the plan)
| condition | n | acc | yes-recall | no-recall | null yes-rate |
|---|---|---|---|---|---|
| real (in-distribution control) | 54 | 0.889 | **1.000** | 0.833 | 0.333 |
| **novel labels** | 54 | 0.704 | **0.222** | 0.944 | 0.111 |

## Verdict
- Compositional accuracy ≥0.95 on all seeds with novel labels: **FAILED** (0.704 overall).
- The failure is one-sided: with real labels yes-recall is 1.000; with novel labels it collapses to
  0.222 — the student defaults to "no" even when the stated chain supports "yes".
- Null control passes in both conditions (0.333 / 0.111, gate ≤0.38): the student does detect
  missing evidence. So this is specifically a failure to compose **unseen label strings** into an
  affirmative answer, not a general failure of the format.
- Consistent with `NATIVE_REASONING_PROBE_RESULT.md`: the student reliably handles labels and
  relations it was trained on; both unstated retrieval and novel-label composition break it.

## Decision
- Do not widen gates or reframe as success. No promotion. `c91a3c2d…` frozen, adapter separate.
- A genuine advance requires **changing how it learns** — a lesson teaching composition with
  held-out labels, pre-registered with fixed gates. Another read-only interface is unlikely to
  help.
