# Mentra V20 — post-evaluation publication verification
**2026-11-10. Publication metadata only.** This does NOT revise V20 preregistration, model code, case splits, seed results or scientific adjudication. V20's full 1,120-trial evaluation was scored before ordinary-path publication, but **after** the prospectively committed remote preregistration lock 4e84a7e3215ef0fc7a54a68b6f9d1012bd72fa45.

After the frozen evaluation, the following **original bytes** were committed and read back from connected GitHub at their ordinary paths:

| Path | Git blob SHA-1 verified |
|---|---|
| mentra/unknown_guard_certification.py | 2b9b813c54ec19f71a017230a378a99c89d419e4 |
| mentra/unknown_guard_certification_study.py | 76ec32fc1e1164fe1bc7c843bc15df9fafd195aa |
| tests/test_unknown_guard_certification.py | ff2b81ab38345781dde0075922f243500c79eb10 |
| docs/research/NATIVE_UNSUPPLIED_FEATURE_CERT_V20_PREREG_2026-11-10.md | 1c4e1b9d9eef3e18a67afe329cbd3295c9a3b386 |

All three executable/test blob hashes **exactly match the source hash locks committed before fresh scoring**. The complete detailed local prereg blob matches the full local protocol SHA-256 98dc4bdf695977c9f5210f12aa62971177ae9b837e125fe24ba64bd193d0a73d. The V19 publication gap was resolved immediately before V20: all three V19 executable blobs matched their own pre-V19 hashes as well.

The V20 adjudication was committed as docs/research/NATIVE_UNSUPPLIED_FEATURE_CERT_V20_ADJUDICATION_2026-11-10.md at commit 48707fd1b27b78fa1db6713c62020fa34b49e2e3, before the V20 executable files were subsequently published. Its sentence about the then-unpublished local source correctly describes **the status when it was written**; this attestation supersedes that publication-status sentence, **not any scientific claims or numeric results**.

Full raw per-trial local JSON (not entirely committed to GitHub) has 1,706,000 UTF-8 bytes and SHA-256 690c96fbf7109754074f404bc1cf3cbfcb17a1975319d22b84c9f8a86f55eef7. Its reproducible local evidence ZIP has SHA-256 2b359222327b0201528454f3cf1d28cde7ae16b2309209674ee704b5d8e9aaa7 and includes code, tests, protocol, 1,120 records, detailed local adjudication, aggregates, and logs. Running the frozen seed set again is a replay, **not fresh replication**.

**Local validation:** 288/288 scoped tests passed with original native MentraLM/tokenizer/initializer code present. GitHub combined status for commit 9e9972a0b00888afdde26b14f4c721dcc12cfcd1 reported **zero status checks**, and the associated PR-triggered workflow query returned **zero runs**. No claim of full original-repository CI, GitHub Actions, or an end-to-end language-model benchmark is made.

The V20 scientific judgment remains **IN-CLASS DETECTION FEASIBILITY PASS; FOUR-LITERAL OUT-OF-CLASS SAFETY FAIL; NO ADAPTIVE ADVANTAGE OVER EQUALLY INFORMED FIXED COVER; COHERENT EVIDENCE/LATE-DRIFT UNSOLVED**.

Keep PR #26 **open, draft and unmerged**; all prior Foundation V1 and V17–V19 verdicts unchanged.
