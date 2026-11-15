"""Simple per-stage text ingestion, document splits, exact deduplication and leakage audit."""
from __future__ import annotations

import glob
import hashlib
import json
import math
from dataclasses import dataclass

from ..tokenization.bpe import ByteBPE, digest


@dataclass
class StageData:
    name: str
    train: list[dict]
    heldout: list[dict]
    duplicates: int
    leakage: int = 0

    def tokens(self, tokenizer, split='train'):
        return sum(len(tokenizer.encode(d['text']))+1 for d in getattr(self,split))


@dataclass
class StageDataset:
    stages: dict[str, StageData]

    @classmethod
    def load(cls, curriculum):
        stages={};earlier=set()
        for stage in curriculum.stages:
            paths=set()
            for pattern in stage.data_paths:
                resolved=curriculum.resolve(pattern)
                matches=[resolved] if resolved.exists() else [type(resolved)(p) for p in glob.glob(str(resolved),recursive=True)]
                if not matches: raise ValueError(f'{stage.name}: missing data path {pattern}')
                for path in matches:
                    if path.is_dir(): paths.update(p for p in path.rglob('*') if p.suffix.lower() in {'.txt','.jsonl'})
                    elif path.suffix.lower() in {'.txt','.jsonl'}: paths.add(path)
                    else: raise ValueError('data files must be .txt or .jsonl')
            docs={};duplicates=0
            for path in sorted(paths):
                if path.suffix.lower()=='.txt': texts=[path.read_text(encoding='utf-8')]
                else:
                    texts=[]
                    for number,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
                        if not line.strip(): continue
                        try:
                            record=json.loads(line)
                            if not isinstance(record,dict) or not isinstance(record.get('text'),str): raise TypeError('expected {"text":"..."}')
                            texts.append(record['text'])
                        except (ValueError,TypeError) as e: raise ValueError(f'{path}:{number}: {e}') from e
                for text in texts:
                    if not text.strip(): continue
                    sha=hashlib.sha256(text.encode()).hexdigest()
                    if sha in docs: duplicates+=1;continue
                    docs[sha]={'id':sha,'sha256':sha,'text':text}
            if not docs: raise ValueError(f'{stage.name}: no nonempty documents')
            duplicates+=len(set(docs)&earlier);earlier.update(docs)
            seed=curriculum.raw.get('split_seed',42)
            ordered=sorted(docs,key=lambda h:hashlib.sha256(f'{seed}:{h}'.encode()).hexdigest())
            count=min(len(docs)-1,max(1,math.ceil(len(docs)*curriculum.raw.get('heldout_fraction',.1)))) if len(docs)>1 else 0
            held=set(ordered[:count])
            stages[stage.name]=StageData(stage.name,[docs[h] for h in ordered if h not in held],
                                        [docs[h] for h in ordered if h in held],duplicates)
        train={d['sha256'] for s in stages.values() for d in s.train}
        held={d['sha256'] for s in stages.values() for d in s.heldout}
        overlaps=train&held
        for s in stages.values():s.leakage=len({d['sha256'] for d in s.train+s.heldout}&overlaps)
        return cls(stages)

    def validate(self):
        if any(s.leakage for s in self.stages.values()): raise ValueError('train/heldout leakage across stages; remove reused documents')
        if any(not s.heldout for s in self.stages.values()): raise ValueError('each stage needs at least two distinct documents for document-heldout evaluation')

    def validate_tokenizer(self, tokenizer):
        held={d['sha256'] for s in self.stages.values() for d in s.heldout}
        if held & {sha for _,sha in tokenizer.sources}:
            raise ValueError('heldout source leaked into tokenizer fitting')

    def receipts(self):
        return {name:{split:sorted(d['sha256'] for d in getattr(s,split)) for split in ('train','heldout')}
                for name,s in self.stages.items()}

    @property
    def sha256(self): return digest(self.receipts())

    def fit_tokenizer(self, size, *, experiment=False):
        self.validate()
        docs={d['sha256']:d for s in self.stages.values() for d in s.train}
        records=[{**d,'split':'train','approved':True,'license':'user-supplied',
                  'provenance':'staged training input; content supplied by run owner'} for d in docs.values()]
        return ByteBPE.fit(records,vocab_size=size,allow_smaller=True,experiment=experiment)


def model_parameters(cfg):
    return cfg.vocab_size*cfg.d_model + cfg.n_layers*(4*cfg.d_model**2+3*cfg.d_model*cfg.intermediate+2*cfg.d_model)+cfg.d_model


def inspect_data(curriculum, data, tokenizer=None):
    """Warn at 0.1 train tokens/parameter or ten update budgets; heuristic, not adequacy proof."""
    options=curriculum.options(curriculum.stages[0],1)
    cfg=options.configuration();requested=curriculum.raw.get('tokenizer',{}).get('vocab_size',cfg.vocab_size)
    leaks=any(s.leakage for s in data.stages.values())
    if tokenizer is None and not leaks and all(s.heldout for s in data.stages.values()):
        tokenizer=data.fit_tokenizer(requested,experiment=curriculum.raw.get('experiment',False))
    global_train={d['sha256'] for s in data.stages.values() for d in s.train}
    global_held={d['sha256'] for s in data.stages.values() for d in s.heldout}
    leaked=(global_train|({sha for _,sha in tokenizer.sources} if tokenizer else set())) & global_held
    def count(d):return len(tokenizer.encode(d['text']))+1 if tokenizer else len(d['text'].encode())+1
    threshold=max(model_parameters(cfg)//10,10*options.batch_size*options.gradient_accumulation*options.sequence_length)
    result=[]
    for s in data.stages.values():
        train=sum(count(d) for d in s.train);held=sum(count(d) for d in s.heldout)
        warnings=[]
        leakage=len({d['sha256'] for d in s.train+s.heldout}&leaked)
        if train<threshold:warnings.append(f'small stage: {train} TRAIN tokens; rough warning minimum {threshold} for {model_parameters(cfg)} parameters')
        if not s.heldout:warnings.append('need at least two distinct documents to create a heldout split')
        if leakage:warnings.append('TRAIN/HELDOUT LEAKAGE: training is blocked')
        if s.duplicates:warnings.append('exact duplicates detected; within-stage copies removed')
        result.append({'stage':s.name,'documents':len(s.train)+len(s.heldout),
                       'train_documents':len(s.train),'heldout_documents':len(s.heldout),
                       'characters':sum(len(d['text']) for d in s.train+s.heldout),'tokens':train+held,
                       'train_tokens':train,'heldout_tokens':held,'duplicate_count':s.duplicates,'leakage_count':leakage,
                       'warnings':warnings})
    return {'stages':result,'tokenizer_sha256':tokenizer.sha256 if tokenizer else None,
            'actual_vocab_size':tokenizer.vocab_size if tokenizer else 260,'requested_vocab_size':requested,
            'token_count_scope':'fitted TRAIN BPE including EOS' if tokenizer else 'byte+EOS estimate; fitting withheld',
            'data_sha256':data.sha256}
