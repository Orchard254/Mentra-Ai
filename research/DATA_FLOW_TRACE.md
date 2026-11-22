# End-to-end data flow — measured on the accepted student (2026-11-22)

Read-only trace of two prompts through the full pipeline on accepted `98cec6c3`.
Reproduce: `research/../temp pipeline_trace.py` (temp script). All token IDs/norms below are measured.

## The pipeline (source anchors)
1. **Text → tokens** (`src/mentra/tokenization/bpe.py:82-93`): UTF-8 bytes → +4 (raw byte
   tokens 4-259), then every learned BPE merge applied in rank order (ids 260-4095).
   `cat`→`[1389]` (one merged token); `narwhal`→`[114,278,385,293]` (4 tokens).
2. **Tokens → windows** (`src/mentra/data/documents.py:97-150` `answer_windows`): BOS + prompt
   + answer + EOS; only answer positions are supervised (labels elsewhere = 0/PAD); padded
   to 64. For `The cat chased the keeper. Who chased the keeper?\nThe cat.`: supervised
   pairs `(pos,token) = (11,295='The '),(12,1389='cat'),(13,50='.'),(14,2=EOS)`.
3. **Embedding** (`modeling/language.py:130`): token ids → 256-dim vectors via the tied
   embedding matrix.
4. **4 transformer blocks** (`:99-102`,`:131-132`): each = RMSNorm → multi-head causal
   attention (4 heads, RoPE) with residual add → RMSNorm → SwiGLU MLP with residual add.
   Measured activation norm grew 23→27→37→56 (cat) and 26→31→42→62 (narwhal) across blocks.
5. **Final norm** (`:133`): RMSNorm → final hidden state (norm ~22 for both).
6. **Output head** (`:112-114`,`:133`): linear with weights TIED to the embedding table;
   logits = `head(h_final)` = `h·E[token]` for every vocab token. argmax → next token.

## The measured success/failure point
KNOWN `cat`: final hidden → top-5 next tokens `[The 13.1, I 10.0, Student 2.8, a 2.5, .\n 2.5]`
→ greedy emits `[295,1389,50,2]` = `The cat.` ✅ MATCH.

NOVEL `narwhal`: expected answer ids `[295,114,278,385,293,50]` = `The narwhal.`
final hidden → top-5 `[The 12.4, I 12.1, .\n 3.4, ow 3.2, Student 2.8]`
→ greedy emits `[295,114,365,373,50,2]` = `The nurse.` ❌ — it picks the first two bytes
`[114='n',278...]`... actually `114='n'` then substitutes frequent merged tokens `365/373`
→ `nurse`. The model got byte 0 ('n') right; the continuation collapsed to a familiar word.

## Where it breaks
Nothing is wrong in steps 1-5: the novel word is tokenized losslessly, windowed correctly,
and carried through all 4 blocks (norms comparable to the known word). The failure is at
**step 6, the tied-head argmax**: after emitting `The ` and the first byte `n`, the final
state does not select the correct rare continuation bytes; a frequent merged token wins the
dot-product against the tied embedding. This is exactly the output-vocabulary-bound pattern
from VOCAB_GENERALIZATION_MAP.md and the readout drift from the coordination probe — located
to a single, specific operation in the code path.

## Consequence for fixes
- Tokenization/windowing (1-3): correct, lossless — no bug to fix there.
- Representation (4-5): the novel word's information survives the blocks — not absent.
- Decision (6): the only broken step. Any fix must change what the head selects at this
  point, which is why head/tokenizer/decoding/data tweaks were tried and why a genuine
  addressing/copy mechanism (or stronger plan-in-readout supervision) is what remains.
