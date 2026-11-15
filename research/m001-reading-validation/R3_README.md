# Mentra M001-R3 — Native reading rehearsal bridge

**Purpose:** Turn saved raw observations into training exercises for the **original** Mentra native Transformer; distinguish programmed input preparation from actual neural weight learning.

**Actual result:** both scratch seeds learn the four familiar templates (20/20 heldout answers), but a simple lexical retriever also achieves 20/20. With unfamiliar expressions, both models fail all 12 while the lexical baseline achieves 12/12 on this synthetic toy. Note shuffling has no effect. See `REPORT.md`.

**Run:** ingest independent source documents using existing `mentra read`, then explicitly choose nonoverlapping source IDs for research-only `mentra reading-train`:

```bash
mentra reading-train --db output/reading.sqlite --train-sources chapter-1 chapter-2 --val-sources chapter-3 --output-dir output/reading-research --research-only --steps 120
```

This creates a *new random-initialization candidate*; it never continues F1. It uses raw sentence words as targets, and source labels are for provenance/split boundaries only. It may refuse a passage containing too few suitable observations. Test on genuinely disjoint documents and compare with lexical retrieval and zero-update controls before making any inference.

This component is **not a complete reading skill**, does not know what a fact means, and must not become an automatically promoted checkpoint. No paid training, external APIs, model downloads, or third-party source material are required.
