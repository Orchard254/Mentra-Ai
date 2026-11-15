# Proposed written-literacy lesson graph (not proof of mastery)

This is an **ordering guide** to help an Academy controller schedule the 20 original explicit teaching lessons in Batch 04. It is not a fixed rule-based English answer engine: the neural network must learn through weight updates and be evaluated on unseen samples.

- Each skill points to an existing `teaching_document_id` from the Batch 04 TRAIN corpus.
- `prerequisites` form a directed acyclic graph. All prerequisites occur earlier in the ordering.
- Stages `letters`, `sentences`, `stories` are native V2 curriculum buckets; PP1/PP2 are intended educational bands, *not* official curriculum codes.
- `graduation_status` remains `not_assessed` for every skill, with no invented scores or thresholds. Separate protected, never-trained unseen exams are required before claims of mastered skills.
- Letter spelling, printed word shape, and written dialogues cannot demonstrate listening, pronunciation or auditory phonemic skills. Any future real-world assessment of those abilities requires actual audio and human oversight.

The graph is intended to be reviewed alongside the immutable source document and accepted checkpoint lineage. No code or model was trained while writing it.
