# Cross-domain inspiration for span selection (2026-11-24)

Owner reminder: every breakthrough (stealth fighter, airplane) came from another field. Applied
concretely to the current problem — finding an unfamiliar word in an unmarked passage — not as decoration.

## Airplane insight: flight is geometry, not effort
A plane does not flap harder; wing shape makes airflow produce lift. Translating: span selection
should not require a stronger learned pointer; it should use the GEOMETRY already present — the
token-ID embedding space. Identical tokens have identical embedding vectors (tied head). So a
content match can be computed by dot-product attention over the token-ID embeddings at passage
positions, with the cue token's embedding as query. No new "understanding" needed — the matching
signal is structural, like lift from a wing.

## Stealth insight: manage the signature, don't remove it
A stealth fighter does not become invisible; it reshapes its radar signature so returns don't
cohere. Translating: the earlier span test failed because held MERGE tokens had UNTRAINED
embeddings — their "signature" was noise. The fix is not a bigger pointer but choosing a signature
that coheres: byte tokens (ids 4..259) were all trained as inputs, so their embeddings are real.
The byte-only retest (running) reshapes the signature to one that can cohere.

## Concrete next design if the byte-only test still fails
Replace hidden-state content keys with RAW TOKEN-ID EMBEDDINGS at passage positions:
- key_j = embedding.token_emb(passage_token_id_j)   [trained for byte tokens]
- query = embedding.token_emb(cue_last_token_id)    [same space]
- attention = softmax(query · keys / sqrt(d)) → start position
This is the pointer-generator's structural core, implemented with the base's OWN embedding matrix —
no new learned alignment, no exposed/untrained embeddings. Then read LEN tokens by the validated
position mechanism. If this works on byte-only held words, span selection is achieved by geometry,
not by extra training. Fixed gates unchanged; scratch, base frozen.

## Honest boundary
An analogy generates the hypothesis; the test decides. No claim until measured. If even token-
embedding matching fails, debug the reason (e.g. cue hidden not aligned) rather than blame the model.
