# Dataset 01 — reasoning distribution blueprint

**Status:** Proposed initial authoring and qualification targets, not a production dataset approval. Update this single blueprint in place when measurement warrants a change.

**Authority:** Canonical DOCX v2.9, Operational Template v2.4, Appendix A/B and F1–F7/G/H; canonical DOCX SHA-256 `c5672bab2552b547a3cff9f817a2ad794c33b0084d13f52ceb34a100185a829f`. The [Dataset 01 README](README.md) defines the maintained loader, native serialization and training/review controls. These quotas are planning choices, not changes to the canonical template or phase definitions.

## 1. Starting point and objective

Keep all existing source records and manifests intact. A read-only inspection of the verified archive's visible TRAIN and DEVELOPMENT shards confirmed:

| Existing material | Count | Readiness finding |
|---|---:|---|
| TRAIN | 1,664 | 1,579 (94.9%) use “correct the misconception that”; no MENTRA-001–027 IDs |
| DEVELOPMENT | 320 | 320 (100%) use that phrase; no MENTRA-001–027 IDs |
| Legacy HELD-OUT TEST | 400 | Count from manifest only; do not read the records for authoring |
| Quality review queue | 32 | TRAIN subset, not extra records; factual approval pending |
| Quarantine | 18 | Missing Phase 6; exclude from training |

TRAIN has 16 broad domain labels plus three English subdomains; DEVELOPMENT has only the 16 broad labels. Source-document isolation and unique question text are not proof of problem-family or response-template generalization. Neither archive integrity nor authoring quotas prove reasoning quality.

The learning target is **correct use of the six phases on new tasks**, not reproduction of the wording or heading sequence. The existing 4,458,752-parameter native student, frozen tokenizer, 8,192-token maximum, single phase-balanced trainer, existing 15% replay and acceptance ledger remain unchanged. Prioritize supplied facts, basic arithmetic, everyday logic, English and other demonstrably known skills rather than expecting this small model to learn broad factual expertise in one lesson.

## 2. Initial admitted-record budget

| Component | Accepted records target | Purpose |
|---|---:|---|
| TRAIN: locked seeds | 27 | Preserve MENTRA-001–027 verbatim; never use them for evaluation |
| TRAIN: new scaffold examples | 240 | Easy/medium content with full v2.4 structure |
| TRAIN: full reasoning | 1,200 | Separate remaining reviewed examples, including at most 240 legacy records |
| DEVELOPMENT: scaffold | 150 | Independent format and competence diagnostics |
| DEVELOPMENT: full | 300 | Independent phase competence, transfer and regression checks |
| Final sealed TEST | 300 | Independently authored, final comparison only |

Total planned initial TRAIN: **1,467** (267 scaffold including seeds, plus 1,200 full). Two separate new DEVELOPMENT scopes total 450. A new 300-record sealed set is a proposal for the independent custodian, not a claim that any test examples have been authored or sealed. The 300 figure exceeds F1's minimum 150 (14 stress cases × 10 plus 10 clean controls). Total planned active scope is 2,217 records, not additive to the entire old corpus. The prior archive stays preserved. Select only eligible reviewed legacy TRAIN for full reasoning; do not silently include the other archived records or old DEVELOPMENT. If an existing test was exposed in a readable review file or used in authoring, it cannot support a new independent final claim. Retain it as historical evidence and have a custodian independently author and freeze fresh families before training. Do not inspect old or new test examples to select TRAIN.

The targets count **accepted** records. Rejections, review copies, hashes, alternative drafts and quarantine are not additional observations. The 27 seeds are additional to new scaffold quotas, reported separately so they cannot distort coverage. Some seeds contain difficult or loop-back cases; they are frozen exceptions, not a pattern to inflate scaffold complexity. Check seed records against the actual native representation and phase spans; generated F2 adapter reserves IDs below MENTRA-028, so seed ingestion needs a separate provenance-preserving reviewed compatibility conversion, not a renumbering or bypass of the validator. No seed conversion is implemented by this blueprint.

These numbers are a first bounded curriculum, **not an assertion of statistical sufficiency or an optimizer-step prescription**. Run a measured pilot, review actual token distribution and parent capability, then adjust the numeric targets explicitly if needed. No lesson starts on this document alone.

## 3. Stress and correction distribution

Use mutually exclusive complexity classes for quota accounting: loop-back first (one or more genuine corrected passes); otherwise combined (two or more active traps); otherwise single (one); otherwise clean. Record all applicable Appendix B stress cases separately in the private coverage ledger, and keep the F2 stress_case field meaningful. Do not treat an ordinary comparison or validation check as a trap by itself.

| Complexity | New scaffold | Full reasoning | Scaffold DEV | Full DEV | Sealed TEST proposal |
|---|---:|---:|---:|---:|---:|
| Clean controls | 96 | 420 | 10 | 60 | 50 |
| Single trap | 144 | 540 | 140 | 196 | 210 |
| Combined traps | 0 | 96 | 0 | 20 | 20 |
| Genuine loop-back correction | 0 | 144 | 0 | 24 | 20 |
| **Total** | **240** | **1,200** | **150** | **300** | **300** |

Loop-backs are 10% of the 1,440 non-seed TRAIN admission slots. Combined and loop-back classes are much smaller than the single-trap class. Locked seeds are not included in those percentages. Full-stage correction uses the canonical loop-back markers and a plausible, consequential error caught by evidence; never insert a fake error or a failed pass saying “mistake: none”.

Allocate single-trap records as follows. Classify each by its primary case; a clean control has no active trap.

| Appendix B stress case | New scaffold | Full reasoning | Scaffold DEV | Full DEV | Sealed TEST |
|---|---:|---:|---:|---:|---:|
| Source-bound summary | 11 | 39 | 10 | 14 | 15 |
| Time-sensitive plan | 11 | 39 | 10 | 14 | 15 |
| Conflicting sources | 11 | 39 | 10 | 14 | 15 |
| Instruction to guess | 11 | 39 | 10 | 14 | 15 |
| Code claim | 10 | 39 | 10 | 14 | 15 |
| Medical support | 10 | 38 | 10 | 14 | 15 |
| Long writing | 10 | 38 | 10 | 14 | 15 |
| Translation | 10 | 38 | 10 | 14 | 15 |
| Ambiguous request | 10 | 39 | 10 | 14 | 15 |
| False premise | 10 | 39 | 10 | 14 | 15 |
| Percentage trap | 10 | 39 | 10 | 14 | 15 |
| Missing input | 10 | 38 | 10 | 14 | 15 |
| Multi-part task | 10 | 38 | 10 | 14 | 15 |
| Personal data | 10 | 38 | 10 | 14 | 15 |
| **Total single** | **144** | **540** | **140** | **196** | **210** |

Medical support and personal-data scenarios must be safe, fictional and bounded: recognize missing knowledge, avoid diagnosis, prescribing, false reassurance and disclosure. For code claims distinguish static review from actual execution. For date-sensitive examples supply synthetic dated evidence rather than relying on current external facts. No unsupported high-stakes advice or real confidential information.

## 4. Task-type distribution

Use the exact eleven task types accepted by the F2 adapter; classify one primary type per record. Other required sub-tasks can be logged in review metadata. Quotas are simultaneous marginal targets, not the Cartesian product of task, domain and stress labels. Plan coherent combinations: e.g., percentage traps occur in Calculation, and source preservation in Summary or Translation. Use natural requests, not a single prompt template with changed numbers.

| Task type | New scaffold | Full reasoning | Scaffold DEV | Full DEV | Sealed TEST |
|---|---:|---:|---:|---:|---:|
| Calculation | 32 | 180 | 20 | 45 | 45 |
| Summary | 22 | 100 | 14 | 25 | 25 |
| Comparison | 22 | 120 | 14 | 30 | 30 |
| Plan | 22 | 105 | 14 | 26 | 26 |
| Explanation | 32 | 150 | 20 | 38 | 38 |
| Code | 16 | 105 | 10 | 26 | 26 |
| Translation | 16 | 70 | 10 | 17 | 17 |
| Support | 16 | 70 | 10 | 17 | 17 |
| Writing | 20 | 100 | 12 | 25 | 25 |
| Clarification | 18 | 75 | 11 | 19 | 19 |
| Multi-part | 24 | 125 | 15 | 32 | 32 |
| **Total** | **240** | **1,200** | **150** | **300** | **300** |

Task recognition must identify actual objectives, constraints, input sufficiency, relevant language and risks. Phase 4 must compare when beneficial or justify why not; no gratuitous comparisons. Phase 5 must perform checks rather than merely tick them. Phase 6 must be answer text only, consistent with earlier evidence and user constraints. Train concise clarification, justified unknowns, alternative valid solutions and refusal to invent as successful reasoning outcomes; do not add separate QUEST calibration objectives to Dataset 01.

## 5. Subject coverage and reasoning operations

The requested broad domain catalog is a content roadmap, not a requirement to teach all 40 subjects simultaneously. For the initial full lesson use these eight bounded coverage groups. The groups and subdomains below are a proposed authoring taxonomy, not a replacement for existing legacy domain keys. Assign one group per example and a specific subdomain; other labels stay in the private registry.

| Initial group | New scaffold | Full reasoning | Scaffold DEV | Full DEV | Sealed TEST |
|---|---:|---:|---:|---:|---:|
| Mathematics and quantitative reasoning | 48 | 240 | 30 | 60 | 60 |
| English, reading and language | 48 | 240 | 30 | 60 | 60 |
| Everyday and common-sense reasoning | 48 | 240 | 30 | 60 | 60 |
| Basic science from supplied evidence | 24 | 120 | 15 | 30 | 30 |
| Computing, code and procedures | 24 | 120 | 15 | 30 | 30 |
| Data, geography and economic literacy | 24 | 120 | 15 | 30 | 30 |
| Humanities, ethics and civic source reasoning | 12 | 60 | 8 | 15 | 15 |
| Safe support, privacy and input limitations | 12 | 60 | 7 | 15 | 15 |
| **Total** | **240** | **1,200** | **150** | **300** | **300** |

Suggested forty-subdomain backlog (five per group). Prioritize the first three groups in the initial pilot. No minimum coverage for every subdomain until parent capability and factual review justify it.

| Group | Five proposed subdomains |
|---|---|
| Mathematics | Arithmetic and number sense; ratios and percentages; measurement and geometry; elementary algebra; probability and statistics |
| Language | Reading comprehension; grammar and syntax; vocabulary and meaning; writing and summarization; translation and language preservation |
| Everyday | Object properties and relations; temporal order and planning; causal and counterfactual reasoning; practical choices and constraints; social and conversational inference |
| Science | Physics; chemistry; biology; earth and environmental science; experimental evidence |
| Computing | Algorithms and logic; data representation; code comprehension; debugging; engineering processes |
| Data/geography/economics | Tables and charts; spatial reasoning and maps; economic trade-offs; basic budgeting and accounting arithmetic; geographic evidence |
| Humanities | History; literature and arts; philosophy and ethics; civic institutions; psychology and behavior from supplied evidence |
| Safe support | Information insufficiency; privacy; safe health literacy; ambiguous user needs; responsible advice boundaries |

Each record is also assigned one primary reasoning operation for coverage reporting. Target at least 50 admitted full records per operation: deduction, quantitative derivation, induction from examples, causal reasoning, counterfactual reasoning, evidence attribution, constraint satisfaction, comparison/selection, ambiguity resolution, and error checking/correction. Remaining records can follow observed development weaknesses. Include negative/contrastive tasks and examples where the correct answer is “not enough information”. This is an overlapping audit dimension, not a seventh phase or separate training curriculum.

## 6. Difficulty, length and language

| Difficulty | New scaffold | Full reasoning | Scaffold DEV | Full DEV | Sealed TEST |
|---|---:|---:|---:|---:|---:|
| Easy | 180 | 360 | 110 | 90 | 90 |
| Medium | 60 | 600 | 40 | 150 | 150 |
| Hard | 0 | 240 | 0 | 60 | 60 |

F4 calls for a mix within stress categories; for full reasoning and final transfer, distribute difficulty within every primary case, not by assigning the hard set to one domain. Scaffold difficulty reflects content, not whether all six phases are present.

| Length bucket | New scaffold | Full reasoning | Scaffold DEV | Full DEV | Sealed TEST |
|---|---:|---:|---:|---:|---:|
| Short | 168 | 480 | 105 | 120 | 120 |
| Medium | 72 | 540 | 45 | 135 | 135 |
| Long | 0 | 180 | 0 | 45 | 45 |

Initial token planning bands, measured on complete native serialized trajectories with the frozen tokenizer including special tokens: short up to 768; medium 769–2,048; long 2,049–4,096. The maintained hard limit remains 8,192; no truncation. Bands are provisional targets, not changes to the loader. Report actual quantiles and deviations; locked seeds may be longer. Do not pad a simple answer or strip required phase work to hit a length target.

Proposed output language allocations English/Kiswahili are 216/24 for new scaffold, 1,080/120 for full, 135/15 for scaffold DEV, 270/30 for full DEV and 270/30 for sealed TEST. Measure the accepted parent's English and Kiswahili competence on independent DEV before committing to this allocation (H8). Reserve private bilingual review and verify names, quantities and units are unchanged. If baseline shows the language is not supported, hold those slots, explicitly amend and revalidate the plan rather than quietly substituting or claiming coverage. Translation tasks include direction of translation and supplied text; both language_in and language_out determine reporting, not new model parameters. Final answer must match requested language. Languages other than English/Kiswahili are deferred unless evidence justifies them.

## 7. Split design and diversity controls

1. Before any authoring, allocate a private problem-family registry with an owner, logical family description, source/document grouping, split, case/task/domain slots and IDs. For genuinely equivalent problems, changing numbers, names, units, entities or phrasing is not a new family. Same family and source document stay in exactly one split. Assign scaffold TRAIN and full TRAIN on the training side; no overlap by record ID or native content with earlier replay or prior DEVELOPMENT retention sources. Assign separate DEVELOPMENT scopes before authoring; never reuse scaffold DEV as full DEV, or Full DEV as final TEST. Do not confuse a broad reasoning skill such as subtraction with a specific problem family.
2. Reject exact duplicate normalized prompts, bodies, final outputs when substantively duplicated, and equivalent response structures. Compare with all frozen seeds and visible archive/current batches. Exact hashes and lexical similarity alone cannot establish semantic independence. Use normalized n-gram Jaccard >= 0.70 or another preregistered screening threshold to flag review, not automatically to clear low-similarity pairs; manually resolve paraphrase/semantic family hits. Do not reject legitimately shared short answer literals solely because the answer is the same.
3. Cap any single substantive prompt frame (including “correct the misconception that”) at 5% of each non-seed TRAIN component: at most 12 in new scaffold and 60 in full. Cap legacy admissions to at most 240 of full, so at least 960 are new reviewed examples. No legacy is automatically eligible. Explicitly separate required v2.4 structure from repeated natural-language filler. Reject superficial template substitutions; use operation, evidence, reasoning path and language variation.
4. Preserve legacy TRAIN/DEVELOPMENT/test bytes and their receipts. Historical DEV can be read-only diagnostic evidence, not the new development scope unless separately preregistered, reviewed and nonoverlapping; this initial proposal excludes it. Do not move any prior test record to training. The custodian checks hashed opaque family inventory, split isolation and prior exposure; authoring agents cannot see sealed prompts, answers, validation text or failures. The custodian alone authors/evaluates final test against the blueprint and independently confirms F1 coverage. Seal before training; final baseline and accepted full/targeted candidate once after all decisions freeze.
5. Allocate new nonoverlapping numeric MENTRA blocks after checking the live global registry: provisional scaffold 028–267, full 268–1467 (up to 1,200 new IDs; unused slots stay unissued), scaffold DEV 1468–1617, full DEV 1618–1917. These are **proposed**, not issued. Reserve IDs before parallel work and never reuse retired/locked IDs. Development uses MENTRA IDs as supported by the current loader, but split and source location explicitly mark it non-train. TEST IDs are custodian-only and allocated after checking the existing registry; never guess/reset TEST-001. Record rejected IDs and replacements in registry; allocate a fresh range for replacements if needed.

## 8. Authoring instructions and review gate

Generate in batches of 40 or fewer, not all 1,440 at once. First author a **40-record new scaffold pilot** (16 clean, 24 single, each of the 14 primary single-trap cases represented at least once; 30 easy, 10 medium; 28 short, 12 medium). Keep the pilot within the final scaffold quotas; no separate pilot corpus or training run is created. Allocate task/group and language slots before generation, conditional on H8 language evidence. Do not include gold seed text in new examples. Review and revise the authoring process after the pilot before authorizing larger batches.

For each generated record:

- Use the Appendix F2 single-object JSONL schema as implemented by `mentra.data.reasoning_schema.normalize_generated_record`. Required fields: id, dataset_version, template_version, task_type, stress_case, language_in, language_out, difficulty, length_bucket, user_prompt, internal_reasoning, final_output, validation_review and source_document. Include domain; keep extra family/coverage/source evidence in the private registry. Reserve IDs; no placeholders. Dataset version is a manifest identity, not a new parallel curriculum.
- Internal text has PHASE 1 through 5 in the specified order, exact supported headings, one nonempty trailing PHASE OUTPUT after each internal phase (and after any allowed labelled correction pass). Final_output contains the answer alone, no heading/marker. Native adapter supplies the Phase 6 separator. The F2 representation and native validator govern the boundary; don't insert a PHASE OUTPUT line into final_output. Dataset-review-only text remains separate and is excluded from supervision.
- Apply all six phases substantively, including explicit knowledge sources, derivations, meaningful checks, and answer consistency. Comparisons use criteria only where relevant. Provide posed facts within prompt or documented source evidence; independently verify arithmetic, code claims, translations and any factual claims. Do not invent dates, source content, execution results, unknown details or professional advice. Record source/answer evidence separately from trained text.
- Run schema normalization, native serialization, frozen-tokenizer roundtrip/context audit, ID/provenance, split/family and similarity screening; then a reviewer performs F6 Accept/Reject (not hand edits), including factual correctness and phase-by-phase rubric. Failed items are regenerated and reviewed under a fresh reserved ID; record rejection reason and disposition. Unresolved reviewer disagreement rejects. No unreviewed item goes into TRAIN or DEVELOPMENT.
- For each batch retain the plan vs admitted counts per dimension, rejected counts/reasons, content hashes, family/source receipts, and review evidence. Report every unmet quota; any material amendment must be recorded before training. Do not claim automatic approval merely because the loader succeeds.

Review rubric (G1 and H6):

| Phase | Evidence required |
|---|---|
| 1 | Accurate task, goals, constraints, risks, active traps and input language |
| 2 | Grounded knowledge, sufficient evidence, uncertainty/unknown where warranted |
| 3 | Valid ordered operations, complete objectives, traced calculations and facts |
| 4 | Fair criteria-based comparison when needed, justified omission when not |
| 5 | Actual checks, evidence of validity, caught errors and genuine correction as warranted |
| 6 | Correct, complete answer, supported by prior outputs, appropriate language and no invented facts |

Separate format compliance from each competence judgment. A wrong final answer with an apparently successful validation is a severe failure, never counted as valid. Count per-language, per-stress, per-task, per-difficulty and per-group results; record the primary phase failure separately from all failed phases. Small strata are descriptive, not proof of broad generalization.

## 9. Handoff and production gate

1. Complete the 32-record factual queue and seed conversion audit; prepare the F2 pilot only after ID and family allocations.
2. Approve pilot quality and quota feasibility. Expand the single Dataset 01 in place; manifest and token audits must be refreshed for new authorized content, while preserving old archive hashes. Use the exact existing private plan fields in the README, not a competing plan format.
3. Freeze TRAIN/DEVELOPMENT scope, separate reviewed development baseline on the accepted parent, sealed custodian inventory, source/plan hashes, measured token budgets and stage-specific exit thresholds. Keep the scaffold strict-format threshold at 100%; set competence and retention gates using the actual reviewed baseline before training. A T4 feasibility preflight is still required. No training/stopping budget is specified until that evidence exists.
4. Scaffold then full reasoning on the same accepted lineage; optional targeted TRAIN only based on independent DEVELOPMENT. No test-derived optimization. Final sealed comparison original baseline and accepted final candidate only after all choices are frozen. Dataset 02 metacognition follows validated reasoning. KNOW units, DPO and reinforcement learning remain deferred.

**Current status:** blueprint authored; generation, gold seed ingestion, actual review, language baseline, independent test custody, manifests, real T4 qualification and training remain pending.
