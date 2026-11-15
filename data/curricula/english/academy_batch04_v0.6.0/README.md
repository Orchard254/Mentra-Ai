# Mentra Academy original early literacy — Batch 04 v0.6.0

Prepared 2026-11-15 in response to the owner instruction to continue Academy dataset preparation with **KICD as the only external curriculum source**.

This batch contains **32 original TRAIN documents** (20 explicit teaching lessons and 12 short contextual readings), plus **8 original DEVELOPMENT texts**. Every record directly matches the Sol V2 native `mentra.data.documents.load_documents` structure: text SHA-256, source family, version, split, owner-authorized original-content consent, model stage, and provenance.

**Content is original Mentra educational writing, NOT reproduced KICD lessons**, and cannot claim KICD approval or exact sub-strand equivalence. Broad references: KICD revised 2024 PP1 Language Activities, KICD revised 2024 PP2 Language Activities, and KICD revised 2024 Grade 1–3 English Activities (see `SOURCES.md`).

A deliberately text-only focus: written letter forms, word structure, greetings in written dialogue, basic sentences, pronouns, locations, temporal ordering and short stories. This does **not** test speaking, hearing, pronunciation, phonemic awareness, book handling or vision. Any such outcomes must be labelled not assessable by a text-only model.

**Important dependency:** PR #160 remains the canonical 216-record dataset candidate. Batch04 is an **additional native V2 source batch**, on a branch stacked after PR #160. This source batch must be integrated once, with its own 32 TRAIN + 8 DEVELOPMENT records, into an explicitly versioned canonical union (projected **216+40=256** rows: 216 TRAIN + 40 DEVELOPMENT) **only after** Sol runs the compatibility and cross-batch tests and the integration supervisor accepts the result. Do not train simultaneously on both the union and these source files.

Structural QA conducted by author: per-record SHA-256 algorithm known-answer tests, 40 unique IDs and normalized texts, zero exact duplicates across the 256 proposed documents, zero common 12-word phrases between combined TRAIN and DEVELOPMENT. These checks do not establish semantic near-duplicate safety or teacher-level quality. Independent educator/editorial review, PP2 grade alignment audit and actual Python native-loader tests remain pending.

No tokenizer was refit; no neural weights changed, no model training executed and no sealed exam answers released. The original existing dataset PRs remain intact. Public download of these project-original texts is not a blanket external reuse license.


## Editorial update (2026-11-15)

Nine grade-flagged TRAIN passages were rewritten in place with old/new SHA receipts, keeping all original document IDs, skill identities and prerequisites. See `EDITORIAL_REVISION.md`. The prospective combined corpus after the merged Batch05 and Batch06 additions is now **284 documents (237 TRAIN / 47 DEVELOPMENT)**, not the historical 256 projection. Source staging alone is not model-training activation or independent grade certification.
