import json,hashlib,pathlib
p=pathlib.Path(__file__).resolve().parent
read=lambda name:json.loads((p/'results'/name).read_text())
tr=read('summary.json')['seeds'];mc=read('matched.json')['cases'];ab=read('controls.json')['cases'];lg=read('legacy_e120_control.json')['cases'];one=read('onehop_control.json')['runs'];au=read('case_audit.json')['rows']
records={}
for n in (12,24,48):
 for d in (2,3,4,5,8,10):
  x=[r for r in mc if r['nodes']==n and r['depth']==d]
  records[f'{n}nodes_{d}hops']={'multi_correct':sum(z['multi_hop_correct'] for z in x),'onehop_correct':sum(z['single_hop_correct'] for z in x),'symbolic_correct':sum(z['symbolic_correct'] for z in x),'total':sum(z['graph_examples'] for z in x)}
legacy_records={}
for n in (12,24,48):
 for d in (2,3,4,5,8):
  x=[r for r in lg if r['nodes']==n and r['depth']==d]
  legacy_records[f'{n}nodes_{d}hops']={'correct':sum(z['correct'] for z in x),'total':sum(z['total'] for z in x)}
ablations={}
for k in ('random','wrong_request','wrong_root','wrong_row_key','wrong_row_value'):
 x=[r for r in ab if r['ablation']==k]
 ablations[k]={'correct':sum(z['correct'] for z in x),'total':sum(z['total'] for z in x)}
main={
 'study':'E121: shared-hop neural matching on four synthetic typed relations',
 'status':'Research only, does not establish learned autonomous multihop reasoning',
 'frozen_ancestor_parameters_from_E120_report':269407+18385,
 'new_e121_parameters_per_seed':tr[0]['new_params'],
 'total_selected_lineage_parameters_per_seed':269407+18385+tr[0]['new_params'],
 'source_seeds':[s['seed'] for s in tr],
 'learned_parent_source':'E119 frozen type and relation head embeddings',
 'frozen_e120_matcher':'loaded and fingerprinted; NOT used as E121 model weights, tested separately as an iterated baseline',
 'new_node_identity_mechanism':'new independent random 48D vectors per synthetic graph, NOT new natural word meanings',
 'training_hop_lengths':[2,3],
 'training_relation_predicates':['action','part','uses','located_in'],
 'synthetic_edge_truth':'exact deterministic graph path creates training final-node supervision, intermediate paths not supervised',
 'training_steps_per_seed':650,
 'best_checkpoints':[{'seed':s['seed'],'step':s['checkpoint_step'],'dev_score':s['development_score'],'fingerprint':s['new_fingerprint']} for s in tr],
 'heldout':records,'frozen_e120_reuse_2_relation_only':legacy_records,
 'posthoc_negative_controls':ablations,
 'audited_cases':len(au),
 'limitations':['The recurrent loop and hop count are supplied by the architecture.','Synthetic candidate graph has one edge per node per relation; real graph structure can be more complex.','All base E119 alias and parent concepts were trained in E119 before E121; only the random extra nodes are genuinely novel representations.','Two new relation labels have no real-world semantic grounding in this synthetic graph.','Symbolic traversal solves these structured tasks at 100% without neural learning.','Prior E120 scorer iterated already works near-perfectly on long two-relation chains.','The heldout evaluations and controls are not sealed/external and share graph generator biases.','Not authentic E105 or an Academy-qualified lifelong student.']}
(p/'results'/'analysis_summary.json').write_text(json.dumps(main,indent=2))
print(json.dumps({'new_params':main['new_e121_parameters_per_seed'],'ancestor_params':main['frozen_ancestor_parameters_from_E120_report'],'matched48_10':records['48nodes_10hops'],'matched12_4':records['12nodes_4hops'],'legacy48_8':legacy_records['48nodes_8hops'],'ablations':ablations,'audited':len(au)},indent=2))