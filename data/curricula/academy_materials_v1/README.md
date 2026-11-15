# Mentra Academy — materials-first release

**Owner decision:** Prepare all learning materials before the next lessons begin. This release is frozen in preparation: `training_enabled=false`. Do not start any new lessons or alter student weights until the release checklist passes.

The finite **first core course** has **53 competencies** spanning F1–F4, K0–K2 and P1–P3. F0 is engineering diagnostics, not a lesson. Mathematics, Kiswahili, environmental learning, science and computing are separate later subject packs. Audio and vision must not be claimed from text exercises alone.

`units.jsonl` is the authoritative ordered skill inventory. Each unit needs a teacher explanation, an alternative explanation, worked examples, guided practice with teacher-only targets, independent practice, development prompts with no answers, and an assessment design. Existing language-model source documents remain in their six native V2 folders (328 documents, 269 TRAIN and 59 DEVELOPMENT); they are **not duplicated** by this inventory. Instructional exercise banks must not be concatenated into the native next-token corpus.

Original project-authorized material only. KICD is a curriculum design reference, not a source of copied lesson text. Public development sets are not sealed examinations. Protect independently constructed exams outside Git. No model training, tokenizer fitting, student promotion or restarting is authorized by this file.

`scope.json` defines explicit release conditions. No mastery is asserted until native testing, held-out evaluation and retention checks actually run.
