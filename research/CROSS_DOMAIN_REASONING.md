# Cross-domain reasoning on the emission bottleneck (2026-11-24)

Owner Rule 5: use all fields, look from all perspectives; nature-inspired ideas make systems
intelligent. Analogies GENERATE hypotheses — the pre-registered scratch test DECIDES.

## The measured problem (one sentence)
A tied-head student binds unseen words in context but cannot emit them: `logit[v] = h · E[v]`,
and `E[v]` for a never-answer token was pushed *down* by every cross-entropy step in which it was
a negative. The output decision is a fixed global basis whose non-target directions were trained
against.

## Perspective 1 — Mathematics: it is a basis problem, not a memory problem
The head is a rank-1 factorization `logits = E h`: 4096 fixed normals, one per token. Emission =
choose the hyperplane whose normal wins. A never-target token has no trained normal — its direction
is random/pushed-down. You cannot select a basis vector that was never fitted.
**Generalization:** a single global basis cannot cover a space you never sampled. Manifold theory's
answer is a *local coordinate chart* — a per-example frame. The pointer is exactly that: instead of
4096 fixed normals, it builds a frame from the current prompt's positions. Every position gets a
key computed from content, so novel content still has a coordinate. This explains WHY it should
generalize where the head cannot.

## Perspective 2 — Chemistry: form a new bond; do not patch the old atom
Tied weights = one atom forced to bond in two incompatible ways (be an input representation, be an
output normal). For non-target tokens those roles conflict. Patching the head is trying to make
that one atom bond differently — it worked in 14 variants and stayed wrong.
Nature's move: two atoms *approaching do not destroy each other*; their orbitals overlap and form a
new molecular orbital spanning both. The pointer is a new orbital between answer position and
source position. The embedding and the head are intact; a new pathway is added. This is Option B's
real justification — not "it might score higher", but "the old component has two jobs it cannot
both do."

## Perspective 3 — Biology: gene duplication and divergence, not re-optimization
Evolution rarely re-optimizes a single-use gene for a second function. It duplicates: one copy keeps
the old job, the copy diverges to the new one. Input representation and output selection are one
gene doing two jobs. A separate readout is the duplicated copy. This is the same conclusion as the
chemistry view, reached independently — two independent perspectives converging is a signal.

## Perspective 4 — Neuroscience: the head is practiced articulation; the pointer is rehearsal
Human recall of a novel name is not retrieval from a memorized lexicon — it is *reconstruction* from
a sensory trace (Bartlett/Loftus, reconstructive memory), held in working memory by the phonological
loop (Baddeley). The tied head is a practiced motor program: it can articulate trained sounds, not
unpracticed ones. The pointer is the phonological-loop/rehearsal pathway: read what is in front of
you and repeat it. This predicts the exact signature already measured: binding works, emission
fails, copying should work.

## Perspective 5 — Molecular biology: the pointer is tRNA
Translation does not make a ribosome guess an amino acid from a global table by dot product. tRNA
*adapters read a codon in one context and write an amino acid in another*. That is structurally the
pointer: an adapter that reads a token where it is bound and writes it where it is needed. The
tied head has no adapter — it tries to address a token without ever having read it as a target.

## Perspective 6 — Pedagogy (the project's own metaphor)
The Academy is modeled on schooling. Reading instruction has two routes: sight-word vocabulary
(whole-word recognition — the tied head) and decoding (grapheme→phoneme rules — the pointer).
A child with damaged decoding can read taught words but fails *nonwords* — precisely Mentra's
profile on nonce answers. More sight-word drills (closed-set lessons) cannot fix decoding. The
intervention is to teach the rule that reads unfamiliar strings. This reframes the whole recent
sequence: three accepted closed-set lessons were sight-word practice; the pointer is decoding.

## Convergence and honest boundary
Six independent frames say the same thing: keep the representation, add a readout/adapter that
addresses tokens by their position in current context. That is a strong *hypothesis*, not a result.
The scratch test (held exact ≥0.95 on 3 seeds) decides whether the mechanism works at this scale.
Even if it passes, it is a phonological loop, not language: it copies spans, it does not compose
novel structured sentences. Composing novel output is a further design question — and the next place
where cross-domain reasoning will be needed.
