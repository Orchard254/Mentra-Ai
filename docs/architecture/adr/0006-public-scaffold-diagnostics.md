# ADR0006 — Bounded public scaffold diagnostic runner

Owner instructed continuation after scaffold preparation and prior design review.
Independent scientific review is still outstanding. Therefore this runner trains
and selects solely on public data; it never opens reserved confirmation or grants
an accepted or development-exam-passed status. The confirmation gate remains closed.
This supersedes a blanket pause for public diagnostic execution only.

Add training/scaffolds.py inside the existing registered training domain, since
lessons.py owns generic fitting and checkpointed foundation routines and should
remain focused under400 lines. No model/tokenizer/domain changes. Balanced binary
sampling fixes the known16/240single-symbol label imbalance, including old binary
replay. Default legacy sampling remains unchanged. Genuine updates, explicit
parent hashes, immutable origin and retention checks are required.

Training budget/protocol is recorded before execution in SCAFFOLD_RUN.md. Public
stages may advance provisionally for diagnostics; this does not constitute mastery.
A direct-teaching control uses the same origin and a cap matching scaffold steps.
One seed and public results cannot establish an efficiency advantage. Revert for
code rollback; checkpoints remain outside Git with hashes and backup locations.
