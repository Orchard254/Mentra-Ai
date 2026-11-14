"""Run E116 native-error detection and read-only E112 help on a reversed input.

Example: python e116_predict.py noitarepsaxe --parent-seed 1302 --gate-seed 1301
No dictionary answer, expected word, or teacher label is supplied to inference.
"""
from e116_genuine_error_detector import *
import argparse
from e113_cross_skill_repair import proposals_from_memory
from e109_reverse_recovery import tokenize_words,decode_ids

def predict(reversed_input,parent_seed=1302,gate_seed=1301,checkpoint_root=None):
    torch.set_num_threads(1)
    w=reversed_input.lower().strip()
    if not (4<=len(w)<=12 and w.isascii() and w.isalpha()):
        raise ValueError('Reversed input must contain 4–12 lowercase ASCII letters')
    parents,_,_,_=load_parents(parent_seed)
    src,rev=parents[0],parents[3]
    _,memory,bank=load_memory(parent_seed)
    snap=torch.load(Path(checkpoint_root or ROOT_OUT/'results')/f'learned_error_gate_{gate_seed}.pt',weights_only=True,map_location='cpu')
    m=NaturalErrorGate();m.load_state_dict(snap['state']);m.eval().requires_grad_(False)
    if fingerprint(m)!=snap['fingerprint']:raise ValueError('E116 checkpoint fingerprint mismatch')
    x=tokenize_words([w])
    with torch.no_grad():p,_,_=rev(x,src.encoder.chars)
    observed=decode_ids(p[0,:len(w)].argmax(-1))
    feat=feature_from_prob(p[0],observed)
    r={'feat':feat,'error':0} # Dummy label not consulted by neural_probs.
    risk=float(neural_probs(m,[r])[0])
    request=risk>=float(snap['threshold'])
    output=observed;proposal=None
    if request:
        candidates,actions=proposals_from_memory([observed],src,memory,bank)
        if actions[0] is not None:
            proposal=candidates[0];output=proposal
    return {'reversed_input':w,'raw_e109_output':observed,'e116_error_risk':round(risk,6),
            'requests_help':bool(request),'e112_proposal':proposal,'final_output':output,
            'parent_seed':parent_seed,'gate_seed':gate_seed,'no_previous_weights_changed':True}

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('reversed_input');p.add_argument('--parent-seed',type=int,default=1302);p.add_argument('--gate-seed',type=int,default=1301)
  a=p.parse_args();print(json.dumps(predict(a.reversed_input,a.parent_seed,a.gate_seed),indent=2))