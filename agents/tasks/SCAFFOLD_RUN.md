# Frozen public diagnostic run after owner continuation

Base source e4b4efb4e3c32330907c78d5e982b23958c57167. Owner instructed continue.
Earlier design review has selected scaffolds; independent confirmation review is
still pending. ADR0006 permits this bounded PUBLIC diagnostic phase only.

Origin: saved reproduction copy_sequence checkpoint. No student reset. Ordered
stages symbol→position1→position2→position3→combine→same, from prepared seed7207
public data. Symbol/combine training and validation intentionally identical,
measuring finite reproduction only. Reserved confirmation files NEVER opened by
the runner. Hash-check all public inputs against preparation audit before fitting.

Max1000steps/stage; AdamW .001, batch32 including8replay, new binary slots exactly
balanced; old binary replay selects labels uniformly. Seed64+stage index, CPU2threads,
original model width64/2layers/context32. Optimizer reset per stage is declared.
Public threshold ≥95% EACH binary label and earlier validated skill; old COPY≥95%,
engine/symbol-copy100%. Retention drop≤5points at boundaries. Stop on first failed
public gate. No protected exam or accepted candidate promotion.

Run direct-SAME control from the SAME origin with cap equal to executed scaffold
steps, same optimizer/batch/replay and public stopping criteria. Report actual
costs; early stopping can yield unequal executed steps. Record random-model public
baseline, but do not claim matched scratch-training superiority. Count public
initial evaluation, teaching/replay, optimizer steps, tokens and fit time separately.
No additional retries/hyperparameter changes on these data in this run.

Execution complete: public stage2 retention failed; stopped. See research/scaffold-public-run/REVIEW.md. No independent confirmation or official promotion occurred.
