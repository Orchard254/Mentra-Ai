"""Architecture-matched untrained GRU control, committed in primary protocol."""
from pathlib import Path
import json, torch, e138
D=Path(__file__).resolve().parent
train=e138.make_events(9001,90)
test=e138.make_events(21102,24)
trials=e138.assemble_trials(test,1234,3000)
strings=sorted({v for t in trials for v in [t['query'],*t['options']]})
vocab={'<pad>':0,'<unk>':1}
for event in train:
    for s in event['forms']:
        for token in e138.lex(s):
            if token not in vocab:vocab[token]=len(vocab)
res={}
for seed in (17,29,41):
    torch.manual_seed(seed);model=e138.Encoder(vocab)
    emb=e138.encode_many(model,e138.BatchEncoder(vocab),strings)
    r=e138.eval6(trials,emb)
    res[str(seed)]={'correct':r['correct'],'total':r['total'],'accuracy':r['accuracy']}
    print('untrained',seed,r['accuracy'])
(D/'RANDOM_BASELINE.json').write_text(json.dumps(res,indent=2))