# E110 — Instruction-conditioned neural I/O routing (experimental)

## Hypothesis and outcome

A newly trained lightweight neural controller can select between **frozen**
COPY and REVERSE paths using an input instruction, with the correct *output word*
as the only learning target. The user's requested lesson aims to condition one
input on different instructions. This is *routing* across supplied skills, not
proving open-ended input/output understanding.

Architecture is strongly biased: direct identity copy, frozen trained E109
reverse pointer, GRU command encoder. The source word-recognition network and
frozen POS head are loaded and checked but are not required for the COPY path.

## Three local independent random initializations

| Examination | Correct / total | Exact accuracy |
|---|---:|---:|
| trained command new real words | 6,464/6,480 | 99.75% |
| trained command new nonce | 5,120/5,184 | 98.77% |
| compositional command new real | 3,232/3,240 | 99.75% |
| unseen synonyms new real | 1,483/2,430 | 61.03% |
| negated commands new real | 807/1,620 | 49.81% |

Each seed received 270 labeled real words crossed with 8 phrases per operation
(16 total training phrases). The target is the generated correct output
string, not an explicit COPY/REVERSE mode label. Word-type split is independent
of the E109 experiments, but the three E110 runs can reuse some word strings;
treat pooled counts as correlated repeated trials.

**Important limits:**
- High success on **taught instruction families** proves the module routes
  between preexisting operators on new inputs, within the represented lengths.
- New combinations of familiar words like `REVERSE THE WORD` are mostly learned.
- Unseen task synonyms such as `DUPLICATE`/`MIRROR` are **not reliable**.
- Negations like `DO NOT REVERSE` and `DO NOT COPY` remain at chance; no
  compositional language or logical negation demonstrated.
- No official native Mentra Academy single-student F1/F4 checkpoint exists here;
  no accepted foundation sequence is bypassed or promoted.

## Baselines, cost, retention

| Control (balanced COPY/REVERSE) | Typical accuracy |
|---|---:|
| Always copy | 50% |
| Always reverse via E109 | ~49.8% |
| Correct hardcoded mode router + E109 frozen path | ~99.75% |
| Python exact symbolic copy/reverse | 100% |

Trainable neural parameters 5,090 per seed; frozen neural parameters 71,615.
350 optimizer updates ×80 examples = 28,000 presentations per seed.
Source/reverse fingerprints and earlier recognition/POS predictions are checked
before/after. No former model parameter is trainable. New router checkpoint
records exact hashes of its E106/E108/E109 parents and is loaded `weights_only`.
No external model, GPU, API payment, or GitHub Actions job used.

## Risks and next step

The router lacks flexible language parsing and instructions are separate input
fields. For later lessons, train with varied instructions and negative examples
and use a **new protected** command+word test to determine whether it can
understand unseen natural-language commands. Do not choose new hyperparameters
by repeatedly consulting this public report's error cases. Keep this PR draft.

**Protocol timing:** this is a retrospective, developmental experiment documented during execution. Evaluation categories were not independently preregistered or sealed prior to training.