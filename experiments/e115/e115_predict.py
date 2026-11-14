"""Use a saved E115 learned direct-feedback gate, no gold output passed to inference."""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from e115_feedback_gate import (torch,load_parents,load_memory,fingerprint,base_features,candidate_features)
from e113_cross_skill_repair import proposals_from_memory
from e115_direct_feedback import DirectFeedback,direct_scores
from e109_reverse_recovery import tokenize_words,decode_ids

def answer(word,seed=1301):
    if seed not in (1301,1302,1303):raise ValueError('Seed must be 1301/1302/1303')
    if not(word.isalpha() and word.isascii() and word.islower() and 4<=len(word)<=12):
        raise ValueError('Expected one lowercase a-z reversed input, length 4–12')
    parents,_,_,_=load_parents(seed)
    src,_,_,reverse,_,_=parents
    src2,memory,bank=load_memory(seed)
    if fingerprint(src2)!=fingerprint(src):raise ValueError('Parent source mismatch')
    saved=torch.load(HERE/'results_direct'/f'seed_{seed}'/'direct_feedback.pt',weights_only=True)
    if saved['seed']!=seed:raise ValueError('Saved gate seed mismatch')
    if saved['parent_fingerprints']['source']!=fingerprint(src):raise ValueError('Parent hash mismatch')
    net=DirectFeedback();net.load_state_dict(saved['state'],strict=True)
    if fingerprint(net)!=saved['fingerprint']:raise ValueError('Saved gate fingerprint mismatch')
    net.eval().requires_grad_(False)
    with torch.no_grad():p,_,_=reverse(tokenize_words([word]),src.encoder.chars)
    p=p[0]
    initial=decode_ids(p[:len(word)].argmax(-1))
    candidates,acts=proposals_from_memory([initial],src,memory,bank)
    proposed=candidates[0] if acts[0] else None
    r={'observed':initial,'chosen_probs':[float(p[k,ord(initial[k])-96]) for k in range(len(word))],
       'best_probs':[float(p[k].max()) for k in range(len(word))],
       'is_in_bank':initial in bank,'proposal':acts[0],'candidate':proposed,
       'token_probs':p[:len(word)].tolist()}
    r['ask_features']=base_features(r);r['accept_features']=base_features(r)+candidate_features(r)
    score=direct_scores(net,[r])[0]
    accept=proposed is not None and score>=saved['threshold']
    return {'reversed_input':word,'frozen_reverse_output':initial,'frozen_memory_suggestion':proposed,
       'feedback_gate_score':round(score,6),'threshold':saved['threshold'],
       'accepted':accept,'final_output':proposed if accept else initial,
       'scope':'E115 trained candidate-feedback model, not an official Mentra Academy student'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reversed_input');p.add_argument('--seed',type=int,default=1301)
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(answer(a.reversed_input,a.seed),indent=2))