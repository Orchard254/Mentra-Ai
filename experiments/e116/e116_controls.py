"""Train-only classical controls for E116. Same true greedy error data, same splits.
These controls are retrospective additions following first E116 neural evaluation.
"""
from e116_run_cached import read_data,pack,metrics_at,tune_threshold,min_conf_score,SEEDS,np,random,ROOT_OUT
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import json

def main():
    groups,*_=read_data();train=groups['train'];dev=groups['dev'];test=groups['test']
    positives=[r for r in train if r['error']]; negatives=[r for r in train if not r['error']]
    rng=random.Random(116120+1301)
    sample=positives+rng.sample(negatives,len(positives)*35)
    rng.shuffle(sample)
    x,y=pack(sample)
    classifier=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=116,solver='lbfgs',class_weight={0:1,1:5}))
    classifier.fit(x.numpy(),y.numpy())
    p_dev=classifier.predict_proba(pack(dev)[0].numpy())[:,1];thr,m_dev=tune_threshold(p_dev,dev,.001)
    p_test=classifier.predict_proba(pack(test)[0].numpy())[:,1]
    results={'classical_logistic':{'dev':m_dev,'test':metrics_at(p_test,test,thr),'threshold':thr},'post_hoc_comparator':True}
    for name,scores in [('prob_at_second_position',lambda rows:np.asarray([1-float(r['feat'][2]) for r in rows])),
                        ('first_two_same',lambda rows:np.asarray([float(r['feat'][-4]) for r in rows])),
                        ('min_confidence',min_conf_score)]:
        d=scores(dev);t,m=tune_threshold(d,dev,.001)
        results[name]={'dev':m,'test':metrics_at(scores(test),test,t),'threshold':t}
    (ROOT_OUT/'results'/'controls.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()