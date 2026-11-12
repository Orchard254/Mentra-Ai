# Public scaffold pilot: new position learned, retention blocked progression

Base main: e4b4efb4e3c32330907c78d5e982b23958c57167. Owner requested continuation.
Independent capability review remains pending; ADR0006 permits bounded public
training, without opening reserved confirmation or granting mastery. All outputs
are provisional diagnostics. Source original model/tokenizer remains unchanged.

Executed command:
    .venv/bin/mentra foundation-scaffold --parent output/foundations-reproduction/copy_sequence-candidate.pt --data-dir output/comparison-scaffold-prepared --audit research/comparison-scaffold/preparation-audit.json --output-dir output/scaffold-public-run --max-steps 1000

| Stage | Public validation | Per-class result | Steps | Outcome |
|---|---|---|---|---|
| Single symbol SAME |246/256 (96.09375%)|16/16 same,230/240different|300|Provisional prerequisite pass |
| Position1 |126/128 (98.4375%)|64/64same,62/64different|800|Provisional public pass |
| Position2 |127/128 (99.21875%)|64/64same,63/64different|1000|FAIL: earlier retention |

After position2: single-symbol equality237/256 (92.578125%), earlier position1
120/128 (93.75%). Old copying validation127/128 (99.21875%), engine/symbol-copy
100%. Retention gate correctly stopped before position3, combination or whole
SAME. Last provisional passing checkpoint is position1-candidate.pt; durable
artifact ID libfile_2bf13541694881918d9191ba96808418, digest in results.json.
All parent/child checkpoints remain unaccepted; public_validation_pass is distinct
from development_pass and officially_accepted (both false).

Single-symbol results reproduce the finite inventory; no novel-symbol claim.
Positional validation uses withheld operand pools, but has been queried repeatedly
for selection. It is public development evidence, not independent confirmation.
These probes show a practical retention problem during new learning. They do not
prove a particular weight-interference mechanism or general rule abstraction.

Direct whole-SAME control cloned the original COPY parent and executed2100steps,
matching the scaffold's total2100steps. Public validation107/128 (83.59375%).
Targets differ from the last positional stage, so 83.6% versus99.2% cannot be
interpreted as a fair whole-equality improvement. The scaffold never reached its
whole-equality stage; no efficiency conclusion is available. An untrained public
baseline and all actual control metrics are in control.json. Single seed only.

Costs: scaffold2100+control2100=4200optimizer updates,134400example presentations
including33600replay,100800new. Answer-token counts in reports. Fit-loop time
20.405+19.026=39.431seconds excludes setup, data preparation, tests, initial and
boundary scoring and serialization. No paid resource or teacher API.

Balanced sampling fixes16positive/240negative single-symbol imbalance:24new batch
slots have equal binary labels. Each old binary replay draw chooses a label
uniformly;8old slots still split uniformly among prior tasks. This leaves each
old binary skill relatively little practice as the lesson list grows. That is a
plausible remediation target, not a demonstrated cause. Next bounded public
experiment should preserve the position1 parent, compare declared replay budgets
and prioritize actually regressing skills, while holding current data and step
caps fixed. Reserve confirmation stays closed until independent review.

55tests pass; doctor previously passed; new-code Ruff, build and prior architecture
contracts pass. Tests cover per-class gates, balanced sampling, input hash checks,
public-only loading without confirmation files, and existing native update/lineage
and fail-closed progression. Source hashes identify executed code. Final source
has one lint-only rename opt→_opt after launch; executed-source.patch reconstructs
exact executed runner (no behavioral difference), whose SHA256 is in results.

No training retry followed this failure. No reserved confirmation file was read by
the runner. Its audit contains hashes only, and public loader accepts exclusively
train/validation/reproduction names. Earlier preparation authored reservation;
that is not an externally sealed independent exam. Roll back code by reverting
this PR, and learning by restoring preserved position1 or original COPY parent.
