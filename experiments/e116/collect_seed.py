from e116_genuine_error_detector import *
import argparse
p=argparse.ArgumentParser();p.add_argument('seed',type=int);a=p.parse_args()
torch.set_num_threads(1)
vocab,excl=get_dictionary()
parents,_,_,_=load_parents(a.seed)
source,reverse=parents[0],parents[3]
rows=collect(a.seed,vocab,source,reverse)
X=np.stack([r['feat'] for r in rows]);Y=np.array([r['error'] for r in rows],dtype=np.uint8)
np.savez_compressed(ROOT_OUT/f'data_{a.seed}.npz',X=X,y=Y)
errors=[{'word':r['word'],'predicted':r['pred'],'split':r['split']} for r in rows if r['error']]
(ROOT_OUT/f'natural_errors_{a.seed}.json').write_text(json.dumps(errors,indent=2))
print(a.seed,len(vocab),len(errors),'saved',flush=True)