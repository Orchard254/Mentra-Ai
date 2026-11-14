"""Demonstrate E123 inference with full audit metadata (synthetic toy graphs)."""
import argparse,json,sys,torch
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e123_evidence_stop as E
from e119_relational_transfer import fingerprint

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=1301,choices=(1301,1302,1303))
    ap.add_argument('--mode',choices=E.MODES,default='answer')
    ap.add_argument('--depth',type=int,default=5)
    ap.add_argument('--nodes',type=int,default=24)
    ap.add_argument('--graph-seed',type=int,default=120053)
    ap.add_argument('--near-threshold',action='store_true')
    a=ap.parse_args()
    src,old,_=E.load_frozen(a.seed)
    ck=torch.load(HERE/'results'/f'seed_{a.seed}.pt',weights_only=True)
    p=E.EvidencePolicy();p.load_state_dict(ck['state_dict']);p.eval().requires_grad_(False)
    assert fingerprint(p)==ck['fingerprint']
    c=E.make_case(src,E.TEST_ALIASES,a.graph_seed,a.depth,a.nodes,a.mode,a.near_threshold)
    prediction=E.predict(c,old,p,return_trace=True)
    truth=E.exact_oracle(c) # FOR CLI DIAGNOSTICS ONLY; never used by p.
    fmt=lambda z: E.NAMES[z['status']] if 0<=z['status']<4 else 'LIMIT'
    print(json.dumps({'inference_status':fmt(prediction),'inference_answer_id':prediction['answer'],
                      'inference_node':prediction['node'],'oracle_status_audit_only':fmt(truth),
                      'oracle_answer_audit_only':truth['answer'],'oracle_node_audit_only':truth['node'],
                      'correct':E.correct(prediction,truth),'trace':prediction['trace']},indent=2))
if __name__=='__main__':main()