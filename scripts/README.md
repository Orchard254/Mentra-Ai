# Scripts directory policy

This directory contains supporting data builders, corpus audits, diagnostics and historical research utilities. It is not a second production training interface.

## The only production student workflow

- Start the next lesson from the current accepted student with \`mentra v2 continue\`.
- Resume an interrupted run with \`mentra v2 recover\`, using the exact saved run state.
- Evaluate and accept a candidate through the shared \`mentra v2 review-candidate\` process.

All production lesson updates must pass through \`training.continuation\` and the shared \`training.language\` engine. Do not add scripts that instantiate another model, call the trainer as a competing lesson lifecycle, run control arms, or maintain independent acceptance logic.

Old task-specific runners are kept under \`research/archive/\` as historical evidence. They are not supported entry points, fallbacks or training recipes. Data-generation scripts may prepare candidate source documents, but their output must be validated and admitted through the canonical document, split and curriculum checks before training.
