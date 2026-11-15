"""Post-hoc TRAIN-only context check; no gradients, heldout input or acceptance changes."""
from pathlib import Path
import json
import torch
from mentra.artifacts.language import load, restore_model, atomic_json
from mentra.tokenization.bpe import ByteBPE
from mentra.evaluation.blanks import evaluate
repo=Path('/workspace/scratch/1f23dd50e066/blank-published');run=repo/'output/blank-001';protocol=repo/'research/blank-prerequisite/protocol'
torch.set_num_threads(1)
report=json.loads((run/'report.json').read_text())
assert report['decision']['status']=='rejected'
rows=[json.loads(s) for s in (protocol/'teaching.jsonl').read_text().splitlines()]
docs={r['id']:r for r in [json.loads(s) for s in (protocol/'mistake-explanations-documents.jsonl').read_text().splitlines()]}
rows=[{**r,'prompt':docs['blank/'+r['id']]['response_prompt']} for r in rows if r['level']=='B0']
checkpoint=run/'mistake-explanations/step-00000128.pt'
state=load(checkpoint)
tokenizer=ByteBPE.load('/workspace/scratch/1f23dd50e066/mentra-academy/output/academy-baseline/tokenizer.json')
result={'schema':'mentra-posthoc-train-context-diagnostic-v1','checkpoint_sha256':report['arms']['mistake-explanations']['checkpoint_sha256'],
 'weights_sha256':state['weights_sha256'],'split':'train','posthoc':True,'used_for_training':False,'used_for_acceptance':False,
 'warning':'These TRAIN contexts explicitly contain correct answers as teacher feedback. A pass is not unseen learning or blank mastery.',
 'results':evaluate(restore_model(state),tokenizer,rows,64)}
atomic_json(result,run/'posthoc-train-feedback-context.json')
print(json.dumps(result['results']['groups']['level:B0']))
