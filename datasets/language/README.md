# Offline V2 teaching fixture

`authored.jsonl` contains 29 original, fictional documents written for Mentra by
the coding assistant on 2026-11-15. The prose is dedicated under **CC0-1.0**, to
the extent copyright applies. No scraped text, quotations, private facts or paid
material is included. This dedication covers this dataset, not the repository's
software license. Every record carries its own provenance and SHA-256 over exact
UTF-8 text, local location, language, version, stage and source/story/template
family. Source records are the split units, not lines or token windows.

The fixed `mentra-v2-split-42:` SHA-256 family assignment makes buckets 0–1
public development and 2–9 training. Documents use independently written prose,
not a four-word template generator. Same-family and normalized duplicate leakage
are rejected. No sealed final exam is supplied in this public teaching fixture.
Final certification needs separately withheld material; these public development
sources cannot qualify a model. No external downloads are necessary.

Fit BPE on TRAIN records only, before weights are initialized. Fitting on later
TRAIN stages fixes the lineage's vocabulary; it is not neural exposure to those
stages. Teaching selects bounded stages separately. BOS/EOS wrap each document;
DOCSEP is reserved for future audited packing. Each current batch row contains
one document window, never another document after EOS. PAD targets have zero loss.
Stage/provenance labels do not enter model text. Raw document bytes use UTF-8;
the tokenizer retains byte fallback for other languages.

This is a small plumbing/development corpus, not enough evidence to promise
natural sentence or paragraph competence. The V2 development curriculum amendment
is recorded in ADR 0007; legacy F1/F2/K0 results are unchanged. Add more licensed,
varied documents through new versions, preserving frozen tokenizer identity.
