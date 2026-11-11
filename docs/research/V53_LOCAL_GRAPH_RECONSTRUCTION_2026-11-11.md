# V53 independent graph-only reconstruction — development evidence (2026-11-11)

**Status: graph-level local reconstruction; native Mentra CI remains FAILED before runner steps. No full-chain or native-repository result is claimed.**

Repository references: draft PR #26 V52 research head \`7459cc05\`; draft PR #27 V53 branch. This record reproduces only the *generator formulas* from inspected \`Sentence\`, V46 \`examples/action_triplets\`, V44 \`toggle_involution\`, V49 \`_source_parts\`, V50 \`encode_observation\`, and V51 \`development_paid_pools/relabel_pools\`. A separate locally reconstructed V51 parity parser was used to check clean heldout factors; no original full-repository imports, neural weights, or downstream \`task_laws\` were executed. Both codebooks are relabelings of the same historical seeds.

| Development seed (A and B each) | V52 bridge / cycle counts | V53 extra per codebook | V53 repeated original claims per codebook | V53 total verifier bits per codebook |
|---|---:|---:|---:|---:|
| 64701 | 64 / 0 | 36 | 16 | 100 |
| 64702 | 58 / 6 | 40 | 24 | 104 |
| 64703 | 64 / 0 | 45 | 26 | 109 |
| **Across A+B** | **372 / 12** | **242** | **132** | **626** |

**Cost hypothesis:** 384 original +242 added = **626** verifier answers for graph-checking, versus published V52 384+744=**1,128**. This is a **502-query / 44.5%** reduction in this reconstructed *clean-case verifier budget*, NOT a net resource/cost advantage after retries, compute, annotation latency, source learning, or total task training. Among 242 added V53 queries, **132 repeat an original claim** and only 110 are distinct new signatures. Do not describe all as cross-links.

**Graph control:** all 384 counterfactual original single-bit flips and all 242 counterfactual new-bit flips created a signed-graph contradiction and were detected/refused. They are *separate counterfactual runs*, not additional billed oracle calibrations. Clean graphs passed.

**Parser compatibility in reconstructed source:** V53 and V51 clean heldout factor bits were identical for all six A/B calibrations. Each factor channel scored 128/128 heldout examples up to global sign (same as published V51). V53 did not alter the largest-component sizes. **Neither result establishes downstream six-task-chain completion in exact repository code.**

**CI blocker:** two PR/push workflows on PR #27 failed within approximately 2–4 seconds, returned zero job steps, and downloadable job logs returned \`BlobNotFound\`. One annotation exists per failed check but available API actions could not retrieve its contents. Exact root cause is **unknown**. Do not attribute it to runner billing, YAML, or experimental code without evidence.

**Decision:** retain V52 as reliability baseline and PR #26 unchanged; keep PR #27 draft. Require an exact-checkout authentic development benchmark, independent blob/test replay, full one-error audits, action/query cost accounting, and recovery/retry economics before promotion. Protected seeds \`64801–64805\` remain untouched. A lack of actual shared-weight transfer or decreasing total skill acquisition cost remains the central Mentra scientific blocker.
