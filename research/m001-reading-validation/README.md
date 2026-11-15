# Mentra M001-R0 — Active Reading and Evidence Ledger

An **experimental engineering implementation**, not a learned language model.

1. `mentra read --file notes.txt --source chapter-1 --db output/reading.sqlite --purpose "learn the chapter"` records source spans and 4-word temporary sketches.
2. `mentra recall --source chapter-1 --db output/reading.sqlite` returns compact sketches **without consulting original text**.
3. `mentra reading-patterns --source chapter-1 --db output/reading.sqlite` compares observation sketches and proposes provisional shared-word links.
4. `mentra review-reading --source chapter-1 --db output/reading.sqlite` reads original observations and adds one distinctive missed word per note.
5. `mentra inspect-reading --id 1 --db output/reading.sqlite` explicitly shows the original source and uncertainty flags for manual audit.

The raw source is never an automatic truth claim. Negation and quotation are only string flags. Unfamiliar phrasing and entity/role parsing remain unsolved. No existing neural checkpoint changes. `mentra doctor`, `train`, `generate` and accepted Academy code are intended to remain unchanged.

Tests: `PYTHONPATH=src python -m pytest -q tests/test_memory.py tests/test_style_safety.py` for standalone prototype. In full repo, unit tests reside in `tests/unit/test_memory.py` and `tests/unit/test_reading_safety.py`.