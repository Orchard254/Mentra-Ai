# Mentra E120 — Learned composition of frozen relationships (research contract)

**Owner directive:** Experiment with teaching Mentra how to *learn to combine* relationships, instead of using the hand-coded two-hop operation from E119. Do not unfreeze earlier knowledge or silently graduate Academy stages.

## Scientific hypothesis

A small neural module trained only with final output values can learn to bind the parent name from a frozen `alias → parent` skill to an appropriate `parent + relation → value` entry in a shuffled table of competing relationships. It should generalize to new aliases, parent categories not queried in its own training, and altered fact tables, while preserving earlier checkpoints.

## Protocol fixed for E120

- Input fields: frozen E119 type-link parent representation, requested relation (`part` or `action`), 13 frozen parent embeddings repeated for both relations, and 26 candidate output values read from frozen E119 relational memory. Inputs are structured; no free-form language or semantic discovery.
- Neural scorer uses query/key, difference/product, and requested/candidate relation flags. The architecture **encodes a comparison-friendly bias**, though it contains *no programmed graph join* in neural inference.
- Training targets: **correct final value identity only**, no direct label identifying the correct row or intermediate link. Training examples include values randomly permuted across rows so shortcut memorization cannot solve the task.
- Train only 8 parent families (9 aliases), with 2 disjoint dev families (5 aliases). Hold out another 3 complete parent families (6 aliases), plus 8 aliases from train families never shown to the composer. Note: all were already taught in E119; only the E120 *composer* lacks them.
- Train against 6/10/16 candidate rows, select checkpoint on dev loss with 18 candidate rows, test with all 26 candidate rows. 650 optimizer steps and three E119 frozen parent seeds: 1301, 1302, 1303.
- Report exact aggregate of repeated tests, no claim about the number of independent facts: for 6 unseen-family aliases each requested relation is scored 20 times per seed; for 8 unseen-alias examples likewise.
- Compare to hard-coded symbolic graph join, cosine similarity without relation parsing, random untrained network, and old fixed alias/fact shortcut. Ablate query/row keys/relation flags.
- Freeze and fingerprint E119 memory + type models and verify original checkpoint files unchanged. Earlier E106–E118 inherited files remain untouched and are packed exactly as originally saved.
- Do not merge into `main`; keep draft as evidence. No hosted CI because the owner exhausted GitHub Actions credits.

## Success boundaries

Passing the heldout-table test shows learned matching and selecting known structured relations. It **does not** show independent invention of a logical rule from raw language, mastery of new vocabulary, three-hop reasoning, or a superior solution to a simple symbolic graph join. Synthetic counterfactual graph rewiring generates supervision using a programmatic target; this limits claims of autonomous reasoning.