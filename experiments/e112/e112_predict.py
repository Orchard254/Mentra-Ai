"""Load real saved E112 experiment checkpoint(s), predict masked words.

Examples: python e112_predict.py bl_nket p_ncil exasp_ra_ion
Unknown spellings are not uniquely recoverable without extra context.
"""
import argparse, json
import e112_missing_letters as e
import e112_memory as m


def predict_masked(words,seed=1301,mode='auto'):
    src,character=e.load_head(seed)
    source,memory,bank=m.load_memory(seed)
    assert e.fingerprint(src)==e.fingerprint(source)
    for word in words:
        if not 4<=len(word)<=12 or word.count('_') not in (1,2,3):
            raise ValueError('Requires word length 4–12 with 1–3 underscores, e.g. bl_nket')
        e.tokenize_masked([word])
    answers=[]
    for word in words:
        # Mechanical source selection, not a trained generalization/router.
        candidates=[w for w in bank if len(w)==len(word) and all(a=='_' or a==b for a,b in zip(word,w))]
        use_known=mode=='familiar' or (mode=='auto' and bool(candidates))
        if mode not in ('auto','familiar','novel'):raise ValueError('Unknown mode')
        if use_known:
            prediction,confidence=m.predict(memory,source,[word],bank)
            answer=prediction[0]
            # Preserve visible letters; a conflicting candidate is rejected.
            if not all(a=='_' or a==b for a,b in zip(word,answer)):
                answer='<NO_MATCH>'
            answers.append({'input':word,'output':answer,'model':'familiar_closed_bank','confidence':confidence[0],'candidate_matches':len(candidates)})
        else:
            prediction=e.reconstruct(character,src,[word])[0]
            answers.append({'input':word,'output':prediction,'model':'open_vocabulary_character_prediction','candidate_matches':len(candidates)})
    return answers

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('masked_words',nargs='+',help='Use underscores at missing character positions')
    parser.add_argument('--seed',type=int,choices=(1301,1302,1303),default=1301)
    parser.add_argument('--mode',choices=('auto','familiar','novel'),default='auto')
    a=parser.parse_args()
    print(json.dumps(predict_masked(a.masked_words,a.seed,a.mode),indent=2))