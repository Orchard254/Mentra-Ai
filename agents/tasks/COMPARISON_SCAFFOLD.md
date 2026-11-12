# Position-wise comparison scaffolds, G01 development preparation

Owner approved the proposed sequence after design review in #63. This change
prepares and verifies data; it does not execute a third training attempt.
Independent review remains pending, and confirmation is locally reserved, not
externally sealed. Existing failure evidence and copying parent stay intact.

Teach single-symbol SAME; teach POS1/POS2/POS3 on three-symbol operands; teach
ALL on three Boolean outcomes; then teach SAME over three-symbol operands.
The 256 one-character pairs and eight Boolean combinations are exhaustive finite
prerequisites: success is reproduction, not held-out rule generalization.
Balance both labels explicitly in future batch sampling for single-symbol SAME
(16 positive pairs versus240negative pairs in the complete finite inventory).

Source data seed7207. Exclude every length-three operand previously used in COPY,
SAME, public diagnostics, validation, or examinations. Require ALL historical
files explicitly; source hashes recorded, missing files fail. New length-three
operand pools: train1024, validation256, confirmation256, mutually disjoint.
Each positional operation:512train/128validation/128confirmation, balanced labels.
Whole-string SAME:512train/128validation/128confirmation, balanced labels and
four negative-position strata. Choose eligible partners randomly instead of the
first partner. Audit per-position symbol frequencies; this audit alone does not
prove absence of shortcuts. Symbols remain the16 familiar uppercase bytes.

Review before any further training: coverage of historical exclusions, operand
and reverse-pair separation, independent target verification, balanced sampling,
new-lesson parent hashes, each-position and per-class ≥95% thresholds, prior
copying retention≥95% with ≤5point drop. Freeze a bounded step/example budget,
matched direct-SAME control and all-in accounting before execution. Source
preparation alone does not satisfy those training or review requirements.
