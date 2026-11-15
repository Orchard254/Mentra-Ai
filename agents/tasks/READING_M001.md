## R1 evidence-aware reading integration (stacked draft)

Implement `ask-reading` and `study-reading` on top of R0 with a separate deterministic evidence interpreter. Preserve the exact read/closed recall/review boundary, support a small syntactic subset, return claims only with source spans/hashes, report conflicting source statements instead of choosing a side, and abstain on quoted/negated/unsupported constructions. No neural training or accepted checkpoint mutation; the native Academy contract remains binding. The focused M001-R0+R1 local checks pass, while full-repo tests and independent review remain mandatory before merge.

# MENTRA-M001-R0 — Build a read / recall / review diagnostic

Gate: G02 preliminary language/data infrastructure ONLY; G00/G01 official gates not graduated. Based on user instruction to experiment with active reading once, then begin product implementation.

Acceptance before review:
- SQLite exact source span, document source/hash, idempotent reads and safe conflicting source handling.
- Compact first-pass notes; closed-book recall reads only notes; later explicit review may access original text to fill gaps.
- Candidate repeated patterns remain provisional and cannot be promoted to truth. Raw negated/reversed/quoted sentences are intact.
- Existing CLI unchanged for native training/generation, new separate read operations; manifest/ADR and memory unit tests.
- Local unit tests, command smoke, results on 12 synthetic documents and independently authored negative packet; compare full source, equal-word-budget passive and random baselines. Report limitations and no neural updates.
- Because repo clone/network is unavailable in this runtime, full-repository pytest/doctor/architecture checks are required by independent reviewer before merge. GitHub Actions credits exhausted; do not mark hosted CI green.

Out of scope: semantic understanding, accepted model updates, question answering, spaced scheduling, autonomous concept creation, scraping/web, training corpus ingestion, automatic promotion.