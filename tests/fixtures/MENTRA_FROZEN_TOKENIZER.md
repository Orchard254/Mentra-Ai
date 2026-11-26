# Frozen tokenizer test fixture

`mentra-frozen-tokenizer.json` is a copy of the frozen V2 ByteBPE vocabulary used by the
accepted `c91a3c2d…` student. It contains only the tokenizer schema, merge list and token
bytes — **no model weights, no private data, no examination data**.

It is committed so unit tests can exercise the real tokenizer in a clean checkout, where
`output/` and `runs/` are intentionally gitignored. The fixture SHA-256 is pinned in
`tests/unit/test_binding_activation_probe.py`; a mismatch fails the test rather than skipping.
If a live `runs/fresh-academy-v2/tokenizer.json` is present, the test also requires it to
match this fixture, so drift is detected locally.

Checksum: `fd7a416bbdeec0f48daf3fcd79182ee066c92808ff92535737dd078c3dd8c534`
