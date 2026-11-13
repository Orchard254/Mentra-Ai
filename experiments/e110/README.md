# Mentra E110 — INPUT + INSTRUCTION → OUTPUT with frozen learned skills

**EXPLORATORY RESEARCH; NOT official F1/F4 or Academy graduate.** E110 continues the
**E106 surrogate → E108 (frozen POS) → E109 (frozen reversal)** lineage, **not** the
unavailable original E105 checkpoint or an independently accepted native Mentra student.

## Lesson

| Instruction | Input | Output |
|---|---|---|
| `COPY` | `pencil` | `pencil` |
| `REVERSE` | `pencil` | `licnep` |
| `KEEP SAME` | `garden` | `garden` |
| `READ BACKWARDS` | `garden` | `nedrag` |

Each training sample supplies `(instruction, input, correct output)`, **not a teacher
operation class**. A neural character-GRU controller predicts weights for **two
already-supplied computation paths**: deterministic identity copy and the trained
frozen E109 reverse pointer. This teaches *instruction-conditioned routing*, not
new operators, natural-language parsing, arbitrary I/O or noun/verb grammar.

It receives two **explicitly separated fields**, not one free-form text prompt.
Do not describe this as general NLP or a model discovering input/output semantics.

## Reproduce with saved local checkpoints

Extract the complete ZIP preserving `mentra_e106/`, `mentra_e108/`,
`mentra_e109/`, `mentra_e110/` as siblings. Requires PyTorch, `cmudict`, `pytest`.

```
cd mentra_e110
python -m pytest test_e110_input_output.py -q
python e110_input_output.py --seed 1301 --data-seed 91010 --steps 350 --output-dir results_rerun
python e110_predict.py REVERSE pencil
python e110_predict.py COPY pencil
python e110_predict.py 'READ BACKWARDS' garden
```

Only 5,090 new neural parameters trained per source seed. All 71,615 prior
neural parameters of the E106+E108+E109 lineage are frozen and fingerprinted.
Train = 270 new real words not used in any E109 train/dev/test, dev = 54,
heldout real = 135, heldout invented nonce = 108 per seed. Real word types are
disjoint within each E110 run; some may reappear across run seeds. Input lengths
4–12 were already trained during E109; there is no unseen-length claim.

Commands are split into taught phrases, new compositions of familiar phrases,
wholly new synonyms, and counterexamples containing negation. **New synonyms
and negation are expected to expose the limits of this narrow training.**

`python 'COPY/REVERSE'` is the deterministic reliability baseline (100%).
The old E109 reverse path itself occasionally fails, limiting this controller.

We do not commit generated binary checkpoints to GitHub. The full ZIP contains
the actual trusted local checkpoints; the GitHub PR includes executable code,
results and tests, and remains DRAFT / unmerged.

## Results

See [RESEARCH_REPORT.md](RESEARCH_REPORT.md), `results_summary.json` and
per-seed `results/seed_*/report.json` inside the full package.