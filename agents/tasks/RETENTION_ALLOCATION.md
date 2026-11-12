# Frozen public retention-allocation experiment

Owner requested continued training after PR65. Base cc748b12a885eae9a69e641a3ffc73fbcfabdd85.
Question: does allocating explicit review to regressing skills preserve learning
while teaching position2? Keep original model, initial position1 public-passing
weights, same position2 public train/validation, seed66, AdamW .001, batch32,
CPU2threads, reset optimizer. No confirmation data are read. All checkpoints
remain unaccepted and all scores are adaptive public diagnostics.

Three predeclared arms,1000step cap each, check every100, public stopping unchanged:
A:8old slots uniformly allocated,24new (replicate prior baseline).
B:16old slots uniformly allocated,16new (amount control).
C:16old slots with exact quotas symbol6,position1six,copy_sequence2,engine1,
copy_symbol1;16new (allocation treatment). Binary quota draws and new rows balanced.
No selecting arms based on reserved confirmation or adding further retries.

Require ≥95% each binary class for position2 and each old binary skill; copying
≥95%, engine/single-symbol copy100%, and≤5point loss from initial public scores.
Stop each arm on first passing public check or its cap. Report actual new/replay
examples, answer tokens, optimizer steps, time, initial/final weights and immutable
parent hashes. Equal step caps do not imply equal executed steps or new-example
counts. B versus C isolates review allocation; A versus B changes old/new ratio.
One seed and adaptive validation cannot establish general superiority or mastery.
Choose a provisional continuation only among arms meeting every gate; preserve
all failures. No later curriculum stage is included in this bounded experiment.

Executed; see research/retention-allocation/REVIEW.md. No independent confirmation opened. Broader first-only negative gate remains unmet.
