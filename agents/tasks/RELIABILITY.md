# Focused reliability correction after review of PR66

Source baseline eca1d95971d09e39b1f70b8116e233b08bb6b14f. Owner supplied review
recommending reliability work before a larger experiment. Preserve existing model
and candidate; no new curriculum training or confirmation evaluation in this task.

Required behavior: candidate ranking considers weakest class, required SAME
position subgroup and retained skill, with public answer loss tie-breaker. Keep
threshold checks separate; missing required coverage fails. Direct Python K0
trainer must block normal use before side effects; explicit research-only path
must retain unaccepted status. Recover stored candidate into a different path,
verify byte and tensor hashes from committed reference, then reproduce predictions
in an isolated fresh interpreter. Offline native tests cover round-trip/corruption.

Prepare fresh public comparison train/validation balanced over answer classes and
first/middle/last/all-different negatives, excluding old and reserved operands.
Do not read reserved confirmation example files. Do not train on the new data here.

Adapt useful guard from PR59 without merging its conflicting plan/ADRs/pipeline;
PR60 is stacked on59 and remains open. No independent-exam, three-seed superiority
or accepted-prerequisite functionality is claimed. Subsequent studies require
frozen matched budgets/controls and independent review after development gates
actually pass. Follow all native/model/layout tests and preserve historical runs.

Additional required contrast: POS tasks must distinguish off-target changes from target changes; whole-string equality must fail the dataset negative control. Historical POS examples do not establish selective positional comparison.
