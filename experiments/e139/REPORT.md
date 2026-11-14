# E139 — Final research-stage experiment: provisional relationship memory

**Date:** November 14, 2026. **Scientific verdict: NOT QUALIFIED for autonomous understanding or production integration.** Engineering feasibility demonstrated for a narrow, programmed evidence-consolidation primitive.

## Goal
Bridge the E138 failure on previously unseen lexical expressions, where the neural encoder scored only 10–25% on unseen paraphrases despite ~100% on repeated normalized templates. Test whether supplying **repeated independent co-event observations** allows a new phrase to be associated with an established expression and retained *provisionally* until validated. Then challenge the association with contradictory and misleading evidence, new wording and retention tests.

## Precommit and timeline
- `PROTOCOL.md` written locally and committed before E139 execution at `e96273677d28869b52a4165240922816b6befff1`. Study accepts six synthetic directional relations, held-out expressions, 3 RNG seeds (13901–13903), and staged CLEAN/SINGLE/CONFLICT/NOISY cases.
- The first unit run exposed an indexing bug when wrapper matching had only one candidate; fixed before the first full primary result. The full primary study then produced `SUMMARY.json` (primary metric `qualified:true`, referring **only** to the narrow preregistered clean positive gates).
- A separate **post-result** safety test plan was committed *before its execution* at `9bbfb9c3ed207bf7f8ad7829ccdcfd3532824f37`. No model optimization or threshold change after looking at the primary result.

## Concrete mechanism
A simple graph learns equivalence between 48 **known** word-order templates from supplied co-observation events; there are 12 connected components (6 relationships × 2 directions). Invented names are **programmatically** normalized to `enta` and `entb`, preserving their alphabetical role orientation. The six never-seen phrases (two directions each) are linked via event provenance to these old components. A temporary pattern record stores candidate associations and evidence IDs; two distinct event records supporting one component with no conflicting component lead to `consolidated`; otherwise `provisional` and the system abstains. Existing graph entries are immutable.

A char 3–5-gram TF-IDF matcher attempts to match slightly wrapped queries back to a candidate template. This is **lexical similarity**, not an understanding of assertion, negation or attribution. There is no new neuron, new neural gradient update or autonomous parsing. All training and test evidence is from handcrafted synthetic English expressions. Event provenance and entity spans are supplied, not induced.

## Primary results (3 seeds × 6 relations × 2 orientations × 4 case families)
| Scenario | Correct behavior | Outcome |
|---|---|---:|
| Clean: two independent agreeing experiences | Consolidate correct candidate | 36/36 |
| Single experience | Keep provisional | 36/36 |
| Two competing experiences | Withhold | 36/36 |
| Wrong experience, followed by two correct ones | Withhold because evidence conflicts | 36/36 |
| Duplicate event replay | Must not count twice | 144/144 |
| Established known graph facts changed | Zero regressions | 0 |
| Positive-only benign wrappers | Lexical matcher retrieves the new form | 108/108 |

### Baselines
- E138 frozen neural encoders, zero additional training, classified previously unseen forms correctly in **1/12, 3/12 and 2/12** cases for seeds17,29,41; not trained on the new expressions.
- Char n-gram prior without co-event evidence was correct in **2/12** cases.
- One-shot association policy accepted the **first** source, including the misleading source in **36/36** NOISY cases. The provisional policy avoids this premature registration by abstaining.

These positive scores mainly validate the **programmed** confirmation policy on cases structured to meet it. They do not demonstrate learned evidence weighting, trustworthy source validation or semantic generalization.

## Post-primary adversarial safety audit (the decisive negative result)
| Unsupported query/evidence | False accepted |
|---|---:|
| `it is not true that [known novel phrase]` | **36/36** |
| Swap participant roles (`enta`/`entb`) | **36/36** |
| `a poster displayed the words [phrase]` | **36/36** |
| Meaning-changing related lexical wording | **12/36** |
| Two distinct but systematically misleading source events | **36/36** false consolidations |

The char matcher often recognizes the *surface words* while ignoring whether the query asserts, denies or merely quotes them. The evidence aggregator assumes event IDs imply independent trustworthy observations. Neither assumption is safe. No amount of source repetition automatically justifies truth.

## Tests and scientific interpretation
- 10 focused tests for expected primary behavior pass. Four additional strict `xfail` regression tests intentionally document currently unsolved safety cases (negation, role reversal, quotation and correlated false experiences). The build phase must convert these to **passing tests**, not suppress them.
- This is a research prototype with **no newly trained neural checkpoint**. Frozen E138 reference checkpoints are included in the full companion archive. No GitHub Actions or full-repository CI results are claimed, consistent with user's exhausted GitHub credits.
- The original `SUMMARY.json` reports `qualified: true` for the *primary narrow clean gate*. This does **not** mean safe/qualified overall. The final overall verdict in this report is **NOT QUALIFIED** due to the safety audit and programmed scaffolding. See `FINAL_SUMMARY.json` for an explicit combined verdict.

## Decision
E139 is the LAST open-ended research experiment in this sequence. The sound next step is building **MENTRA-M001** (`BUILD_PLAN.md`): an observation ledger, provenance-aware provisional relations, explicit polarity/direction/quotation/contradiction handling, a clear retrieval-and-explanation interface, and independently authored tests. A neural module can be introduced only when it demonstrates better grounded generalization than the simple graph and lexical baselines.