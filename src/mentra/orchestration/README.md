# Orchestration

`runner.py` executes validated external lessons, persists pre-update attempts,
trains the native student, independently evaluates, and atomically accepts or
rejects the candidate. Failed candidates cannot move the safe checkpoint.
Run-local recovery reuses original attempts and cached assessments.

Protected examinations are reserved before inference and cannot be recycled
for candidate tuning within the curriculum ledger. A crash after reservation
without a durable score fails closed and requires a genuinely new exam.
