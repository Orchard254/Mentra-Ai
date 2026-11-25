# Readout feasibility probe — invalid target, no conclusion (2026-11-25)

Probe run on frozen accepted `c91a3c2d…` to test whether superfamily identity is decodable at its
passage position. String-disjoint ridge probes gave real 0.483–0.530 vs shuffle max 0.509–0.564.

**Why this is not evidence:** the probe label was `pool.index(sf) % 2` — the parity of a string's
position in my generator's list. That is an arbitrary external code with no reason to exist in the
model's activations. A negative result says only that the model does not encode my generator's
bookkeeping, not that it lacks the superfamily string at that position. Rule 1/4: check the
measurement before drawing a conclusion from it.

**What already establishes feasibility for the design class:** the verified position-addressed
readout (`READOUT_ADAPTER_RESULT.md`, `READOUT_VALIDATION_RESULT.md`) copies held-out real-BPE token
strings from frozen-base summaries at 1.0 on 3 seeds with base SHA unchanged. The proposed binding
readout is the same mechanism class (position-addressed read from frozen states) with a
subject-conditioned query; it does not require the base to encode parity or semantic identity of a
novel string.

**What remains genuinely untested:** whether a learned subject-conditioned pointer can select the
correct chain's superfamily position among two competing chains from frozen hidden states. That is
exactly what the pre-registered `ADDITIVE_BINDING_READOUT_DESIGN.md` would test, with fixed gates and
a falsification condition. No conclusion about it from the invalid probe.

**Decision:** discard this probe's numbers; do not use them to accept or reject the design. Request
implementation approval for the pre-registered readout, with its existing gates. No promotion,
no gate widening, `c91a3c2d…` frozen.
