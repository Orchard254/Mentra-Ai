# memory subsystem

**R2 refinement:** Candidate generation starts with shared words in the short-term note sketches. The original source is inspected only after a pair attracts attention, and that interpretation is provisional. Reversed roles/negation cannot automatically be resolved from notes alone. No candidate is forced if notes have no shared tokens; this can miss genuine relations.

## R2 — comparison rationale, read-side only

`patterns.py` reads the already-stored SQLite observations in a separate second pass, reports tentative *why* pairs look related (same supported-form source claim, opposite polarity, swapped roles, shared relation/object or lexical overlap only), and cites each original span. It never merges claims or updates native neural weights. A source claim remains distinct from verified world truth; matching source claims are **not independent confirmations**. Runtime is bounded to 250 observations / 40 displayed examples. See ADR 0008 and `research/m001-reading-validation/R2_REPORT.md`.

## R1 evidence-aware retrieval (draft)

`evidence.py` is a conservative, programmed direct-clause interpreter over the local observation ledger. `ask-reading` always distinguishes source claims, source denials, conflicts and abstentions, and returns exact source spans/hashes. `study-reading` joins read → closed-book recall → provisional pattern comparison → optional explicit review → evidence query. **This is not neural understanding, truth verification, model training, or checkpoint promotion.** Unknown grammar, attribution and quotation remain unverified; the native continual-learning skill-retention mechanism is still unimplemented.

**Status:** active for **M001 read-side observation memory only**. The mandatory native student continual-weight update, old-skill retention and promotion mechanisms are STILL UNIMPLEMENTED.

**Current entry point:** `continual.py` holds a local, provenance-aware SQLite observation archive, compact temporary reading sketches, closed-book `recall`, explicit source-based `review`, and surface-overlap hypotheses. All proposals remain `provisional`, never asserted truths. It does not train or alter any native student weights, cannot infer semantic relationships or decide factual truth. It is an inspectable experimental reading interface, **not** the completed Academy memory mechanism.

**Owner's binding requirement:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md) still requires one evolving native student and protected parent/child checkpoint lineage. A future continuation mechanism must verify prior and new skill independently, measure interference, preserve accepted weights and fail closed on regression. G01/G05 remain ungraduated.

**Tests:** `tests/unit/test_memory.py`, `tests/unit/test_reading_safety.py` and CLI integration. Activation rationale and limitations: `docs/architecture/adr/0006-active-reading-memory.md`. The untouched historical findings remain research-only.

**Data privacy:** local SQLite only; operator retains control of storage path and permissions. Unverified observations must never be treated as validated claims.
