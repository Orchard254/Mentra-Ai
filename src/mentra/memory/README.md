# Memory subsystem

`continual.py` selects unique verified prior TRAIN exercises and measures previous
skills on separate public validation probes before and after learning.
It never retrieves answers for student inference. `retention_gate` rejects
missing coverage, changed evidence and configured accuracy regressions.

The exercise trainer accounts for replay using actual non-PAD supervised labels,
with a declared fraction of at least 15%. This is an engineering mechanism, not
evidence that rehearsal prevents catastrophic forgetting.
