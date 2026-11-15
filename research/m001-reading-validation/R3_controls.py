"""POST-RESULT controls frozen in GitHub before first execution."""
from __future__ import annotations
import json
import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from mentra.memory.continual import ReadingMemory
from mentra.modeling.transformer import MentraLM, ModelConfig
from mentra.training.reading import ReadingExample, read_examples, _accuracy

ROOT = Path(__file__).parent
DB = ROOT / 'synthetic_reading.sqlite'
train, _, _ = read_examples(DB,tuple('train-'+str(i) for i in range(4)),128)
val, _, _ = read_examples(DB,tuple('val-'+str(i) for i in range(2)),128)


def char_features(text):
    cleaned=text.lower()
    counts=Counter(cleaned[i:i+n] for n in (2,3,4) for i in range(len(cleaned)-n+1))
    norm=math.sqrt(sum(v*v for v in counts.values()))
    return counts,norm

ftrain=[char_features(x.prompt) for x in train]

def predict_nearest(prompt):
    c,n=char_features(prompt)
    def score(j):
        d,m=ftrain[j]
        return sum(v*d.get(k,0) for k,v in c.items())/(n*m)
    idx=max(range(len(train)),key=score)
    return train[idx].answer

retrieval_count=sum(predict_nearest(x.prompt)==x.answer for x in val)

# Controlled syntactic changes, never part of the fixed training or primary val corpus.
novel_templates=(
    'The {entity} is a river bird and chooses wetlands.',
    'For the {entity}, a mountain fox, home means cliffs.',
    'The {entity} is a desert mouse found among dunes.',
    'The {entity} is a forest cat resting in branches.',
)
# commas are allowed for surface completion; no truth or parsing claims.
mem=ReadingMemory(DB)
for i in range(12):
    sentence=novel_templates[i%4].format(entity=f'w{i:04}')
    mem.read(sentence, f'stress-{i}')
stress,_,_=read_examples(DB, tuple(f'stress-{i}' for i in range(12)),128)
assert len(stress)==12, [(x.prompt,x.answer) for x in stress]

results={'nearest_char_ngram_primary':retrieval_count/len(val),'primary_count':len(val),
         'stress_target_words':[x.answer.strip() for x in stress],
         'stress_nearest_accuracy':sum(predict_nearest(x.prompt)==x.answer for x in stress)/len(stress),
         'models':[]}
for seed in (17,29):
    path=ROOT/f'candidate-{seed}'/'scratch-reading-candidate.pt'
    payload=torch.load(path,weights_only=True,map_location='cpu')
    model=MentraLM(ModelConfig(**payload['config']))
    model.load_state_dict(payload['model'],strict=True)
    orig=_accuracy(model,val[:20])
    # Reassign note text only, preserving its surface length and ordinary morphology.
    notes=[re.match(r'^MEM: ([^\n]*)\n',x.prompt).group(1) for x in val]
    rotated=notes[1:]+notes[:1]
    permuted=[]
    for ex,replacement in zip(val,rotated):
        p=re.sub(r'^MEM: [^\n]*\n',f'MEM: {replacement}\n',ex.prompt)
        permuted.append(replace(ex,prompt=p))
    res={'seed':seed,'primary_exact':orig,'primary_permuted_notes':_accuracy(model,permuted[:20]),
         'changed_wording_exact':_accuracy(model,stress),
         'changed_wording_n':len(stress)}
    results['models'].append(res)
    print(json.dumps(res),flush=True)
print(json.dumps({'baseline_same_templates':results['nearest_char_ngram_primary'],
 'baseline_changed_templates':results['stress_nearest_accuracy'],
 'stress_targets':results['stress_target_words']}),flush=True)
(ROOT/'CONTROLS.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
