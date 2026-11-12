# ADR 0005 — Owner-directed foundation lessons before K0

Status: owner-authorized local implementation, pending code review (2026-11-12).
The user authorized foundational diagnostics and procedural teaching before K0.
This supersedes the earlier requirement to start immediately with K0 alphabet.
Existing alphabet data remains a subsequent curriculum benchmark.

Add data/foundations.py, evaluation/operations.py and training/lessons.py inside
existing active domains. Separate responsibility is justified by the full-size
existing trainer and the need to leave exact corpus recovery unchanged. Register
and test the new files; preserve original Transformer and tokenizer byte-for-byte.

Use a separately named foundation-train CLI with immutable per-stage candidates,
explicit parent hashes, optimizer resets, measured native updates and bounded
replay-assisted retention. Experimental advancement requires held-out task and
retention thresholds. Independent review is still required for official promotion.
The exact protocol and limits are in agents/tasks/FOUNDATIONS.md. Failure stops
progression and leaves parent artifacts intact. No claim of a complete general
new-lesson/K0→K1 product API, scientific superiority or independently sealed exams.
