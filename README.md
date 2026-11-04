# Mentra AI — Teach. Test. Learn. Evolve.

Mentra is an experimental teacher–student language-model research project. Its goal is to investigate whether targeted teaching, evaluation, and progressive improvement can help a small model acquire capabilities efficiently.

## V0.1

The first milestone is a minimal original decoder-only Transformer with UTF-8 byte tokenization, next-token training, text generation, model checkpointing and automated tests. Teacher-guided adaptive curriculum is planned for later milestones, **not yet implemented**.

Run locally: `python -m pip install -r requirements.txt`, `python -m pytest -q`, `python -m mentra.train --preset micro --steps 20`, then `python -m mentra.generate --prompt 'The farmer'`.

The built-in corpus is only a mechanics demonstration. A decrease in training loss alone does not establish generalization or intelligence.

See `ROADMAP.md` for milestones and graduation criteria.
