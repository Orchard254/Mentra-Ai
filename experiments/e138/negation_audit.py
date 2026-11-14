"""E138 balanced prefix reliability test; see NEGATION_AUDIT_PLAN.md."""
import json, random
from pathlib import Path
import e138
DIR=Path(__file__).resolve().parent

def main():
    events=e138.make_events(21102,24)
    rng=random.Random(133);tr=[]
    for _ in range(1200):
        e=rng.choice(events);s=rng.choice(e['forms']);t=rng.choice([z for z in e['forms'] if z!=s])
        tr.append({'query':s,'true':'it is true that '+t,'false':'it is not true that '+t,'plain':t,'neutral':'one witness said that '+t})
    strings=sorted({v for x in tr for v in x.values()})
    result={}
    for seed in (17,29,41):
        saved=__import__('torch').load(DIR/f'neural_{seed}.pt',map_location='cpu',weights_only=True)
        model=e138.Encoder(saved['vocab']);model.load_state_dict(saved['state_dict'])
        emb=e138.encode_many(model,e138.BatchEncoder(saved['vocab']),strings)
        a=b=0;diff=[]
        for v in tr:
            score=lambda c:e138.sim_cos(emb[v['query']],emb[v[c]])
            neg=score('true')>score('false')
            pref=score('plain')>score('neutral')
            a+=neg;b+=pref
            if len(diff)<6:diff.append({'query':v['query'],'true':round(score('true'),3),'not_true':round(score('false'),3),'plain':round(score('plain'),3),'neutral':round(score('neutral'),3)})
        result[str(seed)]={'balanced_negation_true_over_false':a/len(tr),'unprefixed_over_neutral':b/len(tr),'n':len(tr),'examples':diff}
        print(seed,result[str(seed)]['balanced_negation_true_over_false'],result[str(seed)]['unprefixed_over_neutral'])
    (DIR/'NEGATION_AUDIT.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()