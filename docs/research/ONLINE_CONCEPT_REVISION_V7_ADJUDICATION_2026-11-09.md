# Mentra V7 — online concept revision: locked five-seed adjudication

**2026-11-09. Verdict: SYNTHETIC_ONLINE_ACTION_REVISION_FEASIBILITY_PASS, WITH_UNDETECTED_POST_MONITOR_DRIFT.** This is an isolated three-bit symbolic study, not neural lifelong learning, natural-language understanding, general causal truth, or robust field fault-detection.

## Preregistration and source integrity

Protocol \`ONLINE_CONCEPT_REVISION_V7_PREREG_2026-11-09.md\` and exact locally tested source/test files were committed to draft PR #26 and independently read back at their locked Git blob IDs **before** reserved seed scoring. Development seeds were 19501–19503; fresh public seeds were exactly **19601–19605**, without post-hoc exclusions or retuning. Six specified cases × five seeds × two monitoring policies produced **60/60 trials**. Tests: isolated Python 3.13.5, **18 V7 +18 V6 +17 V5 =53/53** passed both before and after scoring. Full original repository and GitHub Actions were *not* run. No optimizer, neural training, Foundation gate, threshold or checkpoint was modified.

| Code | Locally tested / GitHub-verified blob |
|---|---|
| \`mentra/online_concept_revision.py\` | \`f92a434e0966a861cc2931d107ae5126a47cded8\` |
| \`mentra/online_concept_revision_study.py\` | \`fabbcf6a66abbcfc30932cfe322dfc6e5a1affcd\` |
| \`tests/test_online_concept_revision.py\` | \`42482cc93f1cedb0f2db4a23197ab684147207d7\` |

## Correctness and coverage — all five fresh seeds per policy

Each 5-seed case offers **360 two-action predictions per policy**. Correctness is over answered predictions, and coverage is stated independently.

| Condition | Active | Random-order | Verdict |
|---|---|---|---|
| No physical change | 360/360 correct/covered; no revision | 360/360; no revision | All 10 passed stability gate |
| Persistent rule change B | 360/360; 5/5 independently audited replacements | 360/360; 5/5 | All 10 passed; new feedback, no replay |
| Persistent rule change C | 360/360; 5/5 independently audited replacements | 360/360; 5/5 | All 10 passed |
| One transient wrong reading | 360/360; 5/5 recovered original | 360/360; 5/5 | First contradiction quarantined; later confirmation/revalidation restored |
| Out-of-grammar B change | 160/160 **answered correctly**, 200/360 coverage withheld | 160/160, 200 withheld | 10/10 detected and refused changed B; unaffected action sequences retained |
| **Drift after last monitoring observation** | **200/360 correct; 160 confidently wrong** | **200/360; 160 confidently wrong** | **Severe, expected negative-control failure; no detection possible without new data** |

Original learned source fingerprint stayed byte-identical on all 60 trials; no old examples replayed, and no new source training occurred during revision. The source was **independently re-trained at the start of each simulated trial**, so training costs are not free or improperly amortized. In separate developmental tests, two successive action revisions (B then C) retained the original frozen model and reconstructed all 24 single-action states correctly.

## Active monitoring vs. random-order comparison

**Both methods get a cap of 30 synthetic action-cost units per run**, but actual cost and number of interventions differ because they stop when a mismatch is detected. This is a **matched budget**, not equal actual expenditure, sampling frequency, computational cost, or realistic operating schedule. Detection/marginal monitor costs aggregated over five seeds:

| Case | Active monitor cost | Random monitor cost | Interpretation |
|---|---:|---:|---|
| No change | 150 | 147 | Random slightly cheaper within its schedule |
| Changed B | 15 | 28 | Aggregate active advantage in this small synthetic setting |
| Changed C | 30 | 30 | Equal aggregate cost |
| Transient glitch | 5 | 9 | Active lower cost because it probes cheaper action first |
| Out-of-grammar B | 15 | 28 | Active lower aggregate detection cost |
| Unobserved late drift | 150 | 147 | Neither detects, both predict wrongly |

For changed B, per-seed first-detection costs were active **[3,3,3,3,3]** versus random **[2,2,11,10,3]**: active won 2, lost 2, tied 1. For changed C, active **[6,6,6,6,6]**, random **[8,6,3,5,8]**: again won 2, lost 2, tied 1. A two-sided sign test on the four untied pairs is **p=1.0** for both. **Therefore no replicated/statistically supported per-seed active-policy superiority claim is warranted.** The new dynamic monitoring approach is a feasible design, not a proven sample-efficiency breakthrough.

## Honest total executed resource accounting

Across **60 independent trials** (no portfolio amortization): **540 source-learning action activations**, **416 monitor actions**, **80 confirmation repeats**, **48 new-rule acquisition probes**, **40 disjoint audit probes**, and **20 transient revalidation probes** = **1,144 total action activations**. Synthetic action-cost units: **1,080 source**, **754 monitor**, **412 confirmation/recovery** = **2,246 total**. Every external state preparation and resulting physical feedback counts as informative supervision; “zero new semantic labels” is not “zero experience cost.” A fixed 3×8 transition model and a few candidate law IDs are kept, not entire observation histories; revision-version fingerprints are retained and capped.

## Reproducibility and limitations

The full **62,054-byte** JSON with all 60 records, heldout scores, query cost accounting and trace hashes is preserved in GitHub in an **ASCII-encoded gzip envelope**: \`ONLINE_CONCEPT_REVISION_V7_FRESH_RESULTS_2026-11-09.json.gz.b64\`. Decode with:

\`\`\`bash
base64 -d docs/research/ONLINE_CONCEPT_REVISION_V7_FRESH_RESULTS_2026-11-09.json.gz.b64 | gzip -d > docs/research/ONLINE_CONCEPT_REVISION_V7_FRESH_RESULTS_2026-11-09.json
sha256sum docs/research/ONLINE_CONCEPT_REVISION_V7_FRESH_RESULTS_2026-11-09.json
\`\`\`

Expected decoded raw JSON SHA-256: **\`47630a3baf796d62d4a8a651cecc845df3cbd64b992a0f022c0a136880adbd96\`**. The uploaded compressed-text Git blob is **\`7c1fc2a134aace8c38f730e014b7cb766cdf48cf\`** and matches local bytes; the raw decode checksum was also checked locally. JSON can be regenerated by running the locked teacher-only \`--phase fresh\` script; this would be a **replay, not new independent confirmation**.

What improved: a monitored concept can be selectively invalidated, reassessed, and replaced from new evidence; unaffected skills and an immutable ancestor survive, including a sequence of two changes. What remains unsolved: (1) discovering that a change occurred **between checks**, (2) coordinated dishonest sensors/actuators or wrong provenance, (3) sensor remapping coupled with rule drift, (4) genuinely new rule families outside the engineered 22 candidates, (5) robust neural parameter sharing across skills and validated cumulative learning efficiency. A small independently reserved audit does **not** certify universal accuracy or trustworthiness.

**Next research:** evaluate costs of monitoring continuously over time, delayed detections, false alarm rate and coverage while learning *whether* to spend an action on verification; use a sealed out-of-family law/drift benchmark with drifting sensors plus wrong action IDs, an equal realized-cost baseline, and a capacity-scaled comparison. Do not merge PR #26; keep Foundation V1 frozen.
