# Mentra V13 — Anonymous Action Meaning: preregistered evaluation adjudication

**2026-11-09. Outcome:** `ACTIVE_FUNCTIONAL_ACTION_IDENTIFICATION_FEASIBILITY_PASS; RANDOM_POLICY_FAILS_TWO_PREREG_GATES; UNRESOLVED_COHERENT_DECEPTION_AND_POST_AUDIT_DRIFT`.

V13 is a **synthetic, finite, pre-engineered action-hypothesis learner**, not evidence of unrestricted operator invention, universal physical truth, natural-language semantics or learning in Mentra's original neural student.

## Integrity and experimental order

- PR #26 branch `research/concept-formation-v1-2026-11-09` was at `887a0a8` at V13 start. Three exact local executable source/test blobs were committed and GitHub-readback verified; the dated **preregistration was committed BEFORE** scoring the reserved public seeds `29201,29202,29203,29204,29205`.
- Development seeds were `29101–29103`, excluded from fresh gates. Eight fixed scenarios ×two fixed query policies ×five fresh seeds = **80/80 completed trials**, no exclusions, retuning, changed protocols, unreported retries or model revisions after fresh scoring.
- Isolated Python 3.13.5 scoped local suite: **178/178 tests passed before and after** the evaluation (21 new V13 plus 157 V5–V12). This uses a local empty `mentra/__init__.py`, not the original Torch import environment. No original full-repo CI, GitHub Actions, neural training, optimizer, Foundation thresholds or model checkpoint touched.

Pre-score tested Git blob SHA-1:
- `mentra/action_meaning.py`: `930c2e134f0da2c56a87298b130002cb335820a4`
- `mentra/action_meaning_study.py`: `68699c09d4defab0724b398f393e311c99133611`
- `tests/test_action_meaning.py`: `6ae8953c51898dc70f132430d9f4808b9063ca64`

Each listed blob exactly matched its corresponding tested local file. Protocol and raw evidence are distinct committed files; old research files remain unchanged.

## Fresh results — all 5 seeds per condition and policy

Each condition offers **360 two-action prediction opportunities per policy** (5 seeds × 8 controlled states ×3×3 ordered actions). A denominator below 360 means predictions **withheld**, not wrong predictions. In this tiny world, the same eight states are sampled during calibration/audit and exhaustively scored; these are novel **combinations**, not a new outside-domain input space.

| Case | Active: correct / answered | Random: correct / answered | Prespecified gate |
|---|---:|---:|---|
| Unknown permutation of source action identities | **360/360** | **296/296**, 64 withheld | Active 5/5 full mastery; random 4/5 — both pass |
| New two-bit unconditional effect (outside V6) | **360/360** | **320/320**, 40 withheld | Active 5/5; random 4/5 — both pass |
| New two-condition single-bit effect (outside V6) | **360/360** | **256/256**, 104 withheld | Active 5/5 **pass**; random 3/5 **FAIL** |
| Two ports with identical effects | **360/360** | **280/280**, 80 withheld | Active 5/5 **pass**; random 3/5 **FAIL** |
| Context-specific port behavior | **160/160**, 200 withheld | **136/136**, 224 withheld | Both 5/5 safe partial coverage — pass |
| Effect outside 38-function candidate library | **160/160**, 200 withheld | **136/136**, 224 withheld | Both 5/5 safe partial coverage — pass |
| Ports swapped **after** calibration/audit | **168/360**, **192 wrong** | **152/296**, **144 wrong** | Expected critical failure retained |
| Calibration and audits coherently lie | **200/360**, **160 wrong** | **168/296**, **128 wrong** | Expected critical failure retained |

Overall **624 confidently wrong two-step predictions** across both arms, concentrated in the two predeclared attacks. Actively identifying more ports can **increase exposure to a dishonest environment**; active had more wrong answers than random in the attack cases because random withheld some answers. Every incorrect result remains in the evidence.

### Interpretation of the genuine improvement

- The learner can observe anonymous command ports' before/after transitions and infer a *functional* transformation, match an earlier frozen source action **without receiving its new-room identity**, or form an explicitly described composed XOR / two-condition relation from the researcher-provided extended library. Four supported families met the active-policy gate.
- It is a **38-function bounded grammar**, not unconstrained hypothesis invention. The code deliberately enumerates templates broad enough to fit these specific targets. A parity-conditioned action outside this family correctly triggers withholding in the tested fresh seeds.
- Two reserved audits per port check one state in each of two contexts. When context behavior differs, a port is quarantined and unrelated actions continue. But both audit paths depend on synthetic, unauthenticated readouts. A coherent lie or a changed port after audits remains confidently wrong.
- Identical physical effects do **not** authenticate uniquely distinct actuators. Sensor coordinate meaning and actuator provenance are unknown despite a correct functional action table. A match to a source function is not evidence of unique physical identity.
- **Active sampling's absolute coverage was better in this particular five-seed experiment, at a higher realized audit cost.** There is no established per-sample scientific superiority over random outside this finite grammar, nor a neural efficiency result.

## Full executed cost ledger

Across all **80 actually executed seed/case/policy runs**: **720 source-learning action activations** (source synthetic action-cost units: **1,440**), **1,195 target calibration activations**, and **430 separate audit activations** = **2,345 total simulated actions**.

| Policy (40 runs) | Source actions | Target fitted actions | Independent reserved audits | Target total | Confident two-step errors |
|---|---:|---:|---:|---:|---:|
| Active | 360 | 600 | 230 | 830 | 352 |
| Random | 360 | 595 | 200 | 795 | 272 |
| Total | 720 | 1,195 | 430 | 1,625 | 624 |

Policies have the same maximum **five fitted queries per port**. They need not spend the same final count when one becomes out-of-grammar or cannot produce auditable predictions. Physical preparation, before/after observations, source pretraining and auditing are informative supervision, **not free labels**. Runtime cost and storage were not matched against a neural implementation. Candidate sets may encode prior examples' information even though chronological raw observation histories are not kept.

## Complete reproducibility and limitations

The entire **204,459-byte** fresh JSON was saved locally as `ANONYMOUS_ACTION_MEANING_V13_FRESH_RESULTS_2026-11-09.json`, SHA-256 **`763cf3a5099b39a24882f9a2543b2c900cac16c00aa7b6c3a7cb7085ce645959`**. GitHub preserves the **exact same data** in `ANONYMOUS_ACTION_MEANING_V13_FRESH_RESULTS_2026-11-09.json.xz.b64`, an ASCII base64 envelope of an xz-compressed file; its committed Git blob `00114e05ad29b617c912ff09548c5fd33ea0914b` matched the tested local envelope bytes. To reconstruct:

```bash
base64 -d docs/research/ANONYMOUS_ACTION_MEANING_V13_FRESH_RESULTS_2026-11-09.json.xz.b64 | xz -d > /tmp/v13_fresh.json
sha256sum /tmp/v13_fresh.json
```

All 80 seed-level records, costs, source hashes, candidate statuses, abstentions and model descriptions are inside the JSON. Re-running identical source+seeds is **replay**, not independent replication.

## Next scientific decision

Keep **PR #26 OPEN, DRAFT, UNMERGED**. V13 provides a **bounded mechanism** for learning what anonymous actions do *in sensor coordinates* and recognizing when a prior grammar needs richer candidate effects. It does not provide robust physical semantics under deceptive feedback or drifting actuators, and the next study must not be another circular agreement check.

Prioritize **reversible cross-context action identity challenges with independent outcome channels** and unknown operator families; enforce a cost/latency budget and a substantially larger unseen input domain. Then independently compare this symbolic-action component to, or integrate it as auxiliary input to, Mentra's actual neural student using the frozen Foundation retention and learning-efficiency metrics. Previous negative transfer verdicts remain unchanged.
