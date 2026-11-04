# Mentra AI — Teach. Test. Learn. Evolve.

Mentra is a teacher–student language-model research project. Its goal is to test whether targeted lessons and independent evaluation help small original models acquire capabilities efficiently.

## Current status: V0.2 controlled-language milestone

- Original randomly initialized decoder-only PyTorch Transformer with a byte-level UTF-8 tokenizer.
- Reproducible local training, generation and model checkpoints.
- Controlled sentence curriculum with disjoint train, validation and test **sentences**.
- Validation-based best-checkpoint selection and final held-out test.
- Twelve automated tests.

**Verified V0.2 result:** A 254,592-parameter student continued from V0.1 weights and reached **90.7% next-byte accuracy** on a held-out, tightly constrained synthetic grammar. Initial validation next-byte accuracy was 26.5%. This does **not** demonstrate general language competence or reasoning. A teacher LLM is **not connected** yet.

## Quick start

Requires Python 3.10+, PyTorch and pytest.

~~~bash
python -m pip install -r requirements.txt
python -m pytest -q

# Recreate V0.1 foundation weights.
python -m mentra.train --preset micro --steps 20 --data data/foundation.txt --output checkpoints/mentra-v0.1.pt

# Continue from V0.1 using controlled V0.2 sentence data.
python -m mentra.experiment --preset micro --init-from checkpoints/mentra-v0.1.pt --steps 700 --batch-size 24 --lr 0.001 --eval-every 100 --windows 80 --output checkpoints/mentra-v0.2.pt --report reports/language_v0.2.json

python -m mentra.generate --checkpoint checkpoints/mentra-v0.2.pt --prompt 'The farmer' --tokens 100 --temperature 0.6
~~~

The V0.2 experiment deterministically generates data and hashes under data/language_v0.2/. Test data is used **only after** selecting the validation-best model. Training results may vary slightly by platform and PyTorch version. Omit --init-from to run a fresh-weights control.

## Research rules

1. Celebrate incremental wins; never confuse training loss with intelligence.
2. Keep held-out tests separate from training and checkpoint selection.
3. Keep provenance, checkpoints, baselines and regression tests.
4. The sentence dataset has **shared templates and vocabulary across splits**: held-out combinations are not new grammar.
5. The teacher may guide lesson selection later but must not see final test answers.
6. Student inference must not depend on the teacher.
7. Do not scale model size before measuring small-model results.

See ROADMAP.md and RESULTS_V0.2.md for the experiment and limitations.
