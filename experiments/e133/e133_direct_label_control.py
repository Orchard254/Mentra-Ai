"""Post-hoc arm C: teach actual held-category facts in different context, then test paraphrase recall."""
from pathlib import Path
import json, sys
import e133_debug_retrain as D
E=D.E;R=Path(__file__).resolve().parent

def build_c():
    lex=E.Lexicon(E.build_observations())
    B=D.data(lex)['B']
    category=list(B[0])
    for ent,kind in E.HELD.items():
        for v,obj in E.PROPERTIES[kind]:
            category.append(D.as_rec(f'The {ent} {v} {obj}. A {ent} is a type of {kind}.',kind))
            category.append(D.as_rec(f'The classification for a {ent} is {kind}. Today the {ent} {v} {obj}.',kind))
    assert len(category)==144
    originals={tuple(r['tokens']) for group in E.split_evaluation() for r in group}
    assert all(tuple(r['tokens']) not in originals for r in category)
    assert all(len(r['tokens'])<=20 and all(w in lex.ids for w in r['tokens']) for r in category)
    return lex,category,B[1]

def run():
    lex,category,props=build_c()
    (R/'DIRECT_LABEL_SENTENCES.txt').write_text('\n'.join(x['sentence'] for x in category if any(w in x['tokens'] for w in E.HELD))+'\n')
    results={'method':'POST-HOC exploratory directly taught withheld class relationships; no longer untaught analogy','seeds':{}}
    for seed in D.SEEDS:
        m,curve,sha=D.train(seed,'C',(category,props),lex)
        scored=D.score(m,lex,E.build_observations())
        results['seeds'][str(seed)]={'scores':scored,'curve':curve,'sha256':sha}
        print('C',seed,'known',scored['known'],'held_taught',scored['held'],'facts',scored['fact'],'old',scored['familiar'],flush=True)
    (R/'DIRECT_LABEL_CONTROL.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':run()