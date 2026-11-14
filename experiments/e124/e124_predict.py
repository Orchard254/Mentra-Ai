"""Demonstrate an actual saved E124 neural trust prediction.

Generated truth prints AFTER inference as a diagnostic only. New source IDs,
verified past counts and current reports are provided; latent p and truth are
not accessible to TrustNet.
"""
import argparse,json,numpy as np,torch
from pathlib import Path
import e124_trust as T

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--seed',type=int,choices=T.SEEDS,default=1301)
 p.add_argument('--case-seed',type=int,default=842196)
 p.add_argument('--mode',choices=('standard','heavy_copy','positive_copy'),default='positive_copy')
 p.add_argument('--changed-history',action='store_true',help='counterfactual: previously verified source 0 suddenly appears 95% correct')
 a=p.parse_args();torch.set_num_threads(1)
 net,ck=T.load(a.seed)
 b=T.make_batch(a.case_seed,1,kind=a.mode)
 current=float(T.scores(net,b)[0]);origin=b.examples[0]['origins'][0]
 decision='ANSWER 1' if current>=ck['threshold'] else 'ANSWER 0' if current<=1-ck['threshold'] else 'ABSTAIN'
 doc={'model_seed':a.seed,'trust_model_fingerprint':ck['fingerprint'],'decision_threshold_selected_on_dev':ck['threshold'],
      'model_probability_answer_1':round(current,5),'action':decision,
      'observed_history_and_reports':[dict(observed_source_id=x['source_id'],past_successes=x['history_hits'],past_trials=x['history_n'],new_claim=x['vote'],num_copies=x['copies']) for x in b.examples[0]['origins']],
      'current_answer_truth_DIAGNOSTIC_NOT_INPUT':int(b.target[0]),
      'latent_reliability_NOT_INPUT':'hidden from model; only historical success counts used'}
 if a.changed_history:
  feature=b.features.copy();feature[0,0,1]=.95
  cf=T.Batch(feature,b.mask,b.target,b.examples)
  doc['counterfactual_source0_history_changed_to_high_reliability_p1']=round(float(T.scores(net,cf)[0]),5)
  doc['counterfactual_note']='No new optimizer steps; only observed past verification history feature changed.'
 print(json.dumps(doc,indent=2))
if __name__=='__main__':main()