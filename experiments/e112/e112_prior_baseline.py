"""Read-only E106 original recognizer applied to masked words via deletion.
Baseline is naturally incapable of classifying later newly-added E111 hard words.
"""
import argparse, json
import torch
import e112_missing_letters as e
from experiment import tensors,corpus


def run(seed=1301):
    torch.set_num_threads(1)
    parents,_,_,_=e.load_parents(seed)
    src,recognizer=parents[:2]
    data,_=e.make_data();patterns=e.reserved_patterns(data,112031)
    original_bank=list(corpus(1301)[0])
    scores={}
    for n in (1,2,3):
        originals=[w for w in data['familiar'] if w in original_bank]
        missing=[patterns[w][n].replace('_','') for w in originals]
        with torch.no_grad():pred=recognizer(src.encoder(tensors(missing))).argmax(-1).tolist()
        guesses=[original_bank[k] if k<len(original_bank) else '<UNKNOWN>' for k in pred]
        scores[str(n)]={'correct':sum(w==p for w,p in zip(originals,guesses)),'total':len(originals)}
    return {'seed':seed,'description':'Original E106 recognizer, blanks deleted, no E112 training or parent mutation',
            'results':scores}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=1301)
    seed=a.parse_args().seed
    report=run(seed)
    folder=e.HERE/'results'/f'seed_{seed}';(folder/'prior_recognizer_baseline.json').write_text(json.dumps(report,indent=2))
    print(report)