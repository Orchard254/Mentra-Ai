"""CPU-friendly modular neural skill learning on the ORIGINAL MentraLM.

Research engineering, not evidence of general intelligence: a frozen native
Transformer is shared; newly acquired neural adapters are trained on the current
skill only, and older adapters never receive gradients or weight updates.
A newer skill can optionally reuse frozen adapter features via trainable gates.
Unlike a document store, this trains real neural parameters and exports weights.

CLI: python -m mentra.continual train --manifest skills.json --base base.pt
     --checkpoint learned.pt --report report.json
CLI: python -m mentra.continual ask --checkpoint learned.pt --skill name --prompt '...'
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from .model import ModelConfig, MentraLM
from .tokenizer import ByteTokenizer

CHECKPOINT_SCHEMA = 'mentra-modular-continual-v3'
LEGACY_CHECKPOINT_SCHEMA = 'mentra-modular-continual-v1'
PREVIOUS_CHECKPOINT_SCHEMA = 'mentra-modular-continual-v2'


def parameter_digest(parameters):
    h = hashlib.sha256()
    for p in parameters:
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class ResidualSkill(nn.Module):
    """Small learned corrections to hidden states after each original block."""
    def __init__(self, config: ModelConfig, rank: int, previous_count: int, readout_rank: int, attention_rank: int = 0):
        super().__init__()
        self.down = nn.ModuleList(nn.Linear(config.d_model, rank, bias=False)
                                  for _ in range(config.n_layers))
        self.up = nn.ModuleList(nn.Linear(rank, config.d_model, bias=False)
                                for _ in range(config.n_layers))
        for layer in self.up: nn.init.zeros_(layer.weight)
        self.gates = nn.Parameter(torch.full((previous_count,), -2.0))
        # The native output head is frozen with the pretrained representation.
        # This small trainable decoder corrects vocabulary logits for a new skill.
        # rank=0 reconstructs v1 checkpoints without altering their outputs.
        self.readout = (nn.Sequential(nn.Linear(config.d_model, readout_rank, bias=False),
                                      nn.Linear(readout_rank, config.vocab_size, bias=False))
                        if readout_rank else None)
        if self.readout is not None:
            nn.init.zeros_(self.readout[1].weight)
        # A learnable causal attention correction gives each new skill a way
        # to adjust contextual binding without mutating the source model.
        # Rank 0 creates no parameters or state entries (v1/v2 exact restore).
        self.attention_rank = attention_rank
        self.attention_qkv = nn.ModuleList(
            nn.Linear(config.d_model, 3 * attention_rank, bias=False)
            for _ in range(config.n_layers if attention_rank else 0))
        self.attention_out = nn.ModuleList(
            nn.Linear(attention_rank, config.d_model, bias=False)
            for _ in range(config.n_layers if attention_rank else 0))
        for layer in self.attention_out: nn.init.zeros_(layer.weight)

    def at(self, hidden: torch.Tensor, layer: int):
        delta = self.up[layer](torch.tanh(self.down[layer](hidden)))
        if self.attention_rank:
            q, k, v = self.attention_qkv[layer](hidden).chunk(3, dim=-1)
            attention = F.scaled_dot_product_attention(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(1)
            delta = delta + self.attention_out[layer](attention)
        return delta


class ContinualMentra(nn.Module):
    def __init__(self, base: MentraLM, *, rank: int = 8, reuse: bool = True, readout_rank: int | None = None, attention_rank: int = 0):
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= base.cfg.d_model:
            raise ValueError('INVALID_ADAPTER_RANK')
        if readout_rank is None:
            readout_rank = min(16,base.cfg.d_model)
        if type(readout_rank) is not int or not 0 <= readout_rank <= base.cfg.d_model:
            raise ValueError('INVALID_READOUT_RANK')
        if type(attention_rank) is not int or not 0 <= attention_rank <= base.cfg.d_model:
            raise ValueError('INVALID_CAUSAL_ATTENTION_RANK')
        self.attention_rank = attention_rank
        self.readout_rank = readout_rank
        self.native = base
        self.rank = rank
        self.reuse = bool(reuse)
        self.skills = nn.ModuleList()
        self.names: list[str] = []
        for param in self.native.parameters(): param.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # Freeze inference semantics as well as weights (e.g. pretrained dropout).
        self.native.eval()
        for prior in self.skills[:-1]: prior.eval()
        return self

    @property
    def base_hash(self):
        return parameter_digest(self.native.parameters())

    def add_skill(self, name: str):
        if not isinstance(name, str) or not name or len(name) > 64 or not name.replace('_','').replace('-','').isalnum():
            raise ValueError('INVALID_SKILL_NAME')
        if name == 'base' or name in self.names:
            raise ValueError('DUPLICATE_OR_RESERVED_SKILL')
        self.skills.append(ResidualSkill(self.native.cfg,self.rank,len(self.names),self.readout_rank,self.attention_rank))
        self.names.append(name)
        return len(self.skills)-1

    def skill_index(self, skill: str):
        if skill == 'base': return None
        if skill not in self.names: raise ValueError('UNKNOWN_SKILL')
        return self.names.index(skill)

    def current_parameters(self, name: str):
        idx=self.skill_index(name)
        if idx is None or idx != len(self.names)-1:
            raise ValueError('ONLY_CURRENT_NEW_SKILL_CAN_TRAIN')
        return list(self.skills[idx].parameters())

    def seal_skill(self, name: str):
        for p in self.current_parameters(name):p.requires_grad_(False)

    def forward(self, tokens: torch.Tensor, skill: str = 'base'):
        if tokens.dtype != torch.long or tokens.ndim != 2:
            raise ValueError('EXPECTED_LONG_TOKEN_BATCH')
        batch,length=tokens.shape
        if not 1 <= length <= self.native.cfg.context_size:
            raise ValueError('CONTEXT_LENGTH_OUT_OF_RANGE')
        which=self.skill_index(skill)
        positions=torch.arange(length,device=tokens.device)
        x=self.native.token_embedding(tokens)+self.native.position_embedding(positions)[None]
        current = self.skills[which] if which is not None else None
        for layer,block in enumerate(self.native.blocks):
            x=block(x)
            if current is not None:
                # Earlier skills become immutable frozen feature producers.
                if self.reuse and which>0:
                    gates=torch.sigmoid(current.gates)
                    for old_idx in range(which):
                        with torch.no_grad(): prior=self.skills[old_idx].at(x.detach(),layer)
                        x=x+gates[old_idx]*prior
                x=x+current.at(x,layer)
        features = self.native.final_norm(x)
        logits = self.native.head(features)
        if current is not None and current.readout is not None:
            logits = logits + current.readout(features)
        return logits

    @torch.no_grad()
    def complete(self, prompt: str, *, skill: str, max_bytes: int = 40):
        if not isinstance(prompt,str) or not prompt or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('BAD_PROMPT_OR_LENGTH')
        self.skill_index(skill)
        t=ByteTokenizer();ids=t.encode(prompt)
        if len(ids)>=self.native.cfg.context_size:raise ValueError('PROMPT_TOO_LONG')
        was_training=self.training
        self.eval()
        output=[]
        try:
            for _ in range(max_bytes):
                logits=self.forward(torch.tensor([ids[-self.native.cfg.context_size:]],dtype=torch.long),skill)
                nxt=int(logits[0,-1].argmax().item())
                if nxt == 10:break
                ids.append(nxt);output.append(nxt)
        finally:
            self.train(was_training)
        return t.decode(output)

    def export(self,path:Path,*,meta:dict|None=None):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'schema':CHECKPOINT_SCHEMA,'config':asdict(self.native.cfg),
                    'rank':self.rank,'readout_rank':self.readout_rank,'attention_rank':self.attention_rank,
                    'reuse':self.reuse,'names':tuple(self.names),
                    'state_dict':self.state_dict(),'base_hash':self.base_hash,
                    'meta':meta or {}},path)

    @classmethod
    def restore(cls,path:Path):
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(payload,dict) or payload.get('schema') not in (
                LEGACY_CHECKPOINT_SCHEMA, PREVIOUS_CHECKPOINT_SCHEMA, CHECKPOINT_SCHEMA):
            raise ValueError('UNKNOWN_CHECKPOINT_SCHEMA')
        # Version one did not have a trainable vocabulary readout.
        readout_rank = (0 if payload['schema'] == LEGACY_CHECKPOINT_SCHEMA
                        else payload['readout_rank'])
        attention_rank = (payload['attention_rank'] if payload['schema'] == CHECKPOINT_SCHEMA else 0)
        names=payload['names']
        if not isinstance(names,(tuple,list)) or len(set(names))!=len(names):
            raise ValueError('INVALID_CHECKPOINT_SKILLS')
        config=ModelConfig(**payload['config'])
        model=cls(MentraLM(config),rank=payload['rank'],reuse=payload['reuse'],readout_rank=readout_rank,attention_rank=attention_rank)
        for name in names:model.add_skill(name)
        model.load_state_dict(payload['state_dict'],strict=True)
        if model.base_hash!=payload['base_hash']:
            raise AssertionError('NATIVE_MODEL_HASH_MISMATCH')
        for skill_module in model.skills:
            for p in skill_module.parameters(): p.requires_grad_(False)
        model.eval()
        return model


class Example(NamedTuple):
    prompt:str
    answer:str


def read_jsonl(path:Path):
    rows=[]
    with Path(path).open(encoding='utf-8') as fh:
        for line_no,line in enumerate(fh,1):
            if not line.strip(): continue
            try:record=json.loads(line)
            except json.JSONDecodeError as exc:raise ValueError(f'MALFORMED_JSONL_{line_no}') from exc
            if (not isinstance(record,dict) or not isinstance(record.get('prompt'),str)
                or not isinstance(record.get('answer'),str)
                or not record['prompt'] or not record['answer'] or '\n' in record['answer']):
                raise ValueError(f'INVALID_EXAMPLE_{line_no}')
            rows.append(Example(record['prompt'],record['answer']))
    if not rows:raise ValueError('EMPTY_EXAMPLE_FILE')
    if len({r.prompt for r in rows})!=len(rows):raise ValueError('DUPLICATE_PROMPTS')
    return tuple(rows)


def validate_splits(train,val,test,context_size):
    for part in (train,val,test):
        for row in part:
            if (len(row.prompt.encode('utf-8')) + len((row.answer+'\n').encode('utf-8'))>
                    context_size):
                raise ValueError('EXAMPLE_EXCEEDS_NATIVE_CONTEXT')
            if len(row.prompt.encode('utf-8'))<1:
                raise ValueError('EMPTY_PROMPT')
    ps=[{r.prompt for r in part} for part in (train,val,test)]
    if (ps[0]&ps[1] or ps[0]&ps[2] or ps[1]&ps[2]):
        raise ValueError('PROMPT_LEAKAGE_BETWEEN_SPLITS')



def source_fingerprints(path: Path) -> frozenset[str]:
    """Derive stable content hashes of shared raw text, not question suffixes.

    When proof is required, every JSONL row must declare the *actual* raw
    input text as `source_text`, and that text must appear in its prompt.
    This prevents actor/recipient prompt variants of the same sentence from
    masquerading as disjoint training data. It does not prove that user data
    declarations are honest; callers must audit data generation separately.
    """
    seen=[]
    with Path(path).open(encoding='utf-8') as stream:
        for num,line in enumerate(stream,1):
            if not line.strip():continue
            record=json.loads(line)
            raw=record.get('source_text') if isinstance(record,dict) else None
            if (not isinstance(raw,str) or not raw or len(raw)>4096
                    or raw.strip()!=raw or raw not in record.get('prompt','')):
                raise ValueError(f'MISSING_OR_INVALID_SOURCE_TEXT_{num}')
            seen.append(hashlib.sha256(b'mentra-source-text-v1\0'+raw.encode('utf-8')).hexdigest())
    if not seen or len(seen)!=len(set(seen)):
        raise ValueError('DUPLICATE_SOURCE_TEXT_WITHIN_SPLIT')
    return frozenset(seen)


def checked_prior_fingerprints(payload: dict) -> frozenset[str]:
    meta=payload.get('meta',{})
    if not isinstance(meta,dict) or meta.get('strict_source_provenance') is not True:
        raise ValueError('PREVIOUS_CHECKPOINT_LACKS_DISJOINT_PROVENANCE')
    values=meta.get('source_fingerprints')
    if (not isinstance(values,(list,tuple)) or not values or
            len(values)!=len(set(values)) or
            any(not isinstance(v,str) or len(v)!=64 or
                any(ch not in '0123456789abcdef' for ch in v) for v in values)):
        raise ValueError('PREVIOUS_CHECKPOINT_PROVENANCE_MALFORMED')
    return frozenset(values)

def prepare(examples,context_size):
    tok=ByteTokenizer()
    records=[]
    for row in examples:
        p=tok.encode(row.prompt);a=tok.encode(row.answer+'\n')
        if not p or len(p)+len(a)>context_size:raise ValueError('CONTEXT_EXCEEDED')
        # Input contains prompt and prior answer bytes; loss targets answer only.
        tokens=p+a
        x=torch.tensor(tokens[:-1],dtype=torch.long)
        y=torch.tensor(tokens[1:],dtype=torch.long)
        y[:len(p)-1]=-100
        records.append((x,y))
    return records


def batch_tensors(records,indices):
    width=max(len(records[int(i)][0]) for i in indices)
    xs=torch.zeros(len(indices),width,dtype=torch.long)
    ys=torch.full((len(indices),width),-100,dtype=torch.long)
    for j,i in enumerate(indices):
        x,y=records[int(i)];xs[j,:len(x)]=x;ys[j,:len(y)]=y
    return xs,ys


@torch.no_grad()
def teacher_forced_accuracy(model,skill,records):
    right=total=0
    for i in range(0,len(records),16):
        x,y=batch_tensors(records,range(i,min(i+16,len(records))))
        logits=model(x,skill)
        valid=y!=-100
        right+=(logits.argmax(-1)[valid]==y[valid]).sum().item()
        total+=valid.sum().item()
    return right/total if total else 0.0


@torch.no_grad()
def generative_accuracy(model,skill,examples,max_bytes=40):
    right=0
    for row in examples:
        got=model.complete(row.prompt,skill=skill,max_bytes=max_bytes)
        right+=int(got==row.answer)
    return {'right':right,'total':len(examples),'exact_match':right/len(examples)}


def train_current(model,name,train,val,*,steps=200,batch_size=8,lr=.01,
                  eval_every=25,seed=42,mastery_threshold=.95):
    if (type(steps) is not int or not 1<=steps<=5000 or type(batch_size) is not int
        or batch_size<1 or eval_every<1 or lr<=0 or not 0<mastery_threshold<=1):
        raise ValueError('BAD_TRAINING_SETTINGS')
    records=prepare(train,model.native.cfg.context_size)
    val_records=prepare(val,model.native.cfg.context_size)
    params=model.current_parameters(name)
    native_hash=model.base_hash
    previous=[parameter_digest(x.parameters()) for x in list(model.skills)[:-1]]
    optim=torch.optim.AdamW(params,lr=lr,weight_decay=0)
    rng=torch.Generator().manual_seed(seed)
    snapshots=[]
    start=time.process_time()
    qualified=False
    val_generation=None
    last_val_token=0.0
    consecutive=0
    first_qualified=None
    for step in range(1,steps+1):
        model.train()
        inds=torch.randint(len(records),(batch_size,),generator=rng)
        x,y=batch_tensors(records,inds)
        output=model(x,name)
        loss=F.cross_entropy(output.reshape(-1,output.size(-1)),y.reshape(-1),ignore_index=-100)
        optim.zero_grad(set_to_none=True)
        loss.backward();optim.step()
        if step==1 or step%eval_every==0 or step==steps:
            model.eval()
            last_val_token=teacher_forced_accuracy(model,name,val_records)
            # Free generation (not teacher-forced loss) is the actual mastery gate.
            val_generation=generative_accuracy(model,name,val)
            if val_generation['exact_match']>=mastery_threshold:
                consecutive+=1
            else:
                consecutive=0
            snapshots.append({'step':step,'train_loss':round(float(loss.detach()),5),
                              'val_teacher_forced_token_accuracy':round(last_val_token,5),
                              'val_free_generation_exact_match':val_generation['exact_match']})
            if consecutive>=2:
                first_qualified=step
                qualified=True
                break
    elapsed=time.process_time()-start
    if model.base_hash!=native_hash:
        raise AssertionError('NATIVE_SOURCE_MUTATED')
    if [parameter_digest(x.parameters()) for x in list(model.skills)[:-1]]!=previous:
        raise AssertionError('OLD_SKILL_NEURAL_WEIGHTS_MUTATED')
    model.seal_skill(name)
    return {'new_skill':name,'optimizer_steps':step,'first_stable_mastery_step':first_qualified,
            'qualified':qualified,'val_free_generation':val_generation,
            'train_unique_examples':len(train),
            'new_skill_example_presentations':step*batch_size,
            'new_skill_supervised_target_bytes_per_epoch':sum(len((r.answer+'\n').encode('utf-8')) for r in train),
            'old_skill_example_rehearsal':0,'new_skill_parameters':sum(p.numel() for p in params),
            'training_cpu_seconds':round(elapsed,3),'checkpoints':snapshots}


def load_base(path:Path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(payload,dict) or payload.get('tokenizer')!='utf8-bytes-v1':
        raise ValueError('INVALID_MENTRA_SOURCE_CHECKPOINT')
    model=MentraLM(ModelConfig(**payload['config']))
    model.load_state_dict(payload['model'],strict=True)
    model.eval()
    return model


def run_manifest(manifest_path,base_path,checkpoint,report,*,rank=8,reuse=True,readout_rank=None,attention_rank=None,
                 strict_disjoint=False,steps=200,batch_size=8,seed=42,resume=None,
                 allow_unqualified=False,mastery_threshold=.95):
    torch.set_num_threads(2)
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if not isinstance(manifest,dict) or not isinstance(manifest.get('skills'),list) or not manifest['skills']:
        raise ValueError('INVALID_SKILL_MANIFEST')
    if bool(resume)==bool(base_path):
        raise ValueError('SUPPLY_EITHER_BASE_OR_RESUME')
    checkpoint=Path(checkpoint);report=Path(report)
    if checkpoint.exists() or report.exists():
        raise FileExistsError('DO_NOT_OVERWRITE_EXPERIMENT_OR_CHECKPOINT')
    prior_fingerprints=frozenset()
    if resume is not None:
        if strict_disjoint:
            prior_fingerprints=checked_prior_fingerprints(
                torch.load(Path(resume),map_location='cpu',weights_only=True))
        if checkpoint.resolve()==Path(resume).resolve():
            raise ValueError('RESUME_CHECKPOINT_MUST_BE_IMMUTABLE')
        cm=ContinualMentra.restore(resume)
        if (cm.rank!=rank or cm.reuse!=bool(reuse) or
                (readout_rank is not None and cm.readout_rank!=readout_rank) or
                (attention_rank is not None and cm.attention_rank!=attention_rank)):
            raise ValueError('ARCHITECTURE_MISMATCH_RESUME')
        if not allow_unqualified:
            payload = torch.load(Path(resume), map_location='cpu', weights_only=True)
            if payload.get('meta', {}).get('qualified') is not True:
                raise ValueError('REFUSE_RESUME_OF_UNQUALIFIED_PREVIOUS_SKILLS')
    else:
        cm=ContinualMentra(load_base(base_path),rank=rank,reuse=reuse,
                            readout_rank=readout_rank,attention_rank=attention_rank or 0)
    original_names=tuple(cm.names)
    original_digests=[parameter_digest(m.parameters()) for m in cm.skills]
    source_hash=cm.base_hash
    # Resolve/validate all new splits before any optimizer update. No old
    # training data is loaded when the resume mode acquires later skills.
    path_root=Path(manifest_path).resolve().parent
    if not isinstance(manifest['skills'], list) or len(manifest['skills']) > 64:
        raise ValueError('INVALID_SKILL_COUNT')
    loaded=[]
    new_fingerprints=set()
    names=list(original_names)
    for item in manifest['skills']:
        if not isinstance(item,dict) or not all(k in item for k in ('name','train','val','test')):
            raise ValueError('INVALID_SKILL_ENTRY')
        name=item['name']
        if not isinstance(name,str) or name in names:raise ValueError('DUPLICATE_SKILL')
        names.append(name)
        paths=[]
        for key in ('train','val','test'):
            if not isinstance(item[key], str) or not item[key]:
                raise ValueError('UNSAFE_DATASET_PATH')
            rel = Path(item[key])
            source = path_root / rel
            full = source.resolve()
            if (rel.is_absolute() or source.is_symlink() or
                    not full.is_relative_to(path_root)):
                raise ValueError('UNSAFE_DATASET_PATH')
            paths.append(full)
        splits=[read_jsonl(p) for p in paths]
        validate_splits(*splits,cm.native.cfg.context_size)
        if strict_disjoint:
            fingerprints=[source_fingerprints(p) for p in paths]
            joined=set()
            for part in fingerprints:
                if joined.intersection(part):
                    raise ValueError('SOURCE_TEXT_LEAKAGE_BETWEEN_SPLITS')
                joined.update(part)
            if joined.intersection(prior_fingerprints) or joined.intersection(new_fingerprints):
                raise ValueError('SOURCE_TEXT_REPLAY_ACROSS_SKILLS')
            new_fingerprints.update(joined)
        loaded.append((name,*splits))
    measurements=[]
    for idx,(name,train,val,test) in enumerate(loaded):
        cm.add_skill(name)
        training=train_current(cm,name,train,val,steps=steps,batch_size=batch_size,
                               seed=seed+idx,mastery_threshold=mastery_threshold)
        measurements.append({'name':name,'train':training})
        if not training['qualified'] and not allow_unqualified:
            result={'status':'REFUSED_UNQUALIFIED_NEURAL_SKILL',
                    'unqualified_skill':name,'source_native_sha256':source_hash,
                    'previous_skills':list(original_names),'skills':measurements,
                    'checkpoint_exported':False,'old_training_data_replayed':0}
            report.parent.mkdir(parents=True,exist_ok=True)
            report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
            raise RuntimeError('SKILL_NOT_QUALIFIED_NO_CHECKPOINT_EXPORTED: '+name)
    # Independent final test: evaluated AFTER all skill optimizer updates.
    for (name,train,val,test),measurement in zip(loaded,measurements):
        measurement['final_test_teacher_forced']=teacher_forced_accuracy(
            cm,name,prepare(test,cm.native.cfg.context_size))
        measurement['final_test_free_generation']=generative_accuracy(cm,name,test)
    if cm.base_hash!=source_hash:raise AssertionError('SOURCE_CHANGED')
    if [parameter_digest(m.parameters()) for m in cm.skills[:len(original_names)]]!=original_digests:
        raise AssertionError('OLD_NEURAL_SKILLS_CHANGED_ON_RESUME')
    result={'status':('development_unqualified_not_a_model_promotion' if
                      any(not m['train']['qualified'] for m in measurements) else
                      'development_qualified_not_verified_transfer'),
            'source_native_sha256':source_hash,
            'base_checkpoint':str(base_path) if base_path is not None else None,
            'resumed_from':str(resume) if resume is not None else None,
            'previous_skills':list(original_names),
            'rank':cm.rank,'readout_rank':cm.readout_rank,'attention_rank':cm.attention_rank,
            'reuse':cm.reuse,'strict_disjoint_verified':bool(strict_disjoint),
            'skills':measurements,
            'stored_model_parameter_count':sum(p.numel() for p in cm.parameters()),
            'all_old_neural_weights_frozen':True,'old_training_data_replayed':0,'old_training_data_explicitly_loaded':0,'cross_skill_input_disjoint_verified':bool(strict_disjoint),
            'limitations':['Task identities supplied by manifest','No claim of decreasing total learning cost',
                           'No claim of unknown-rule generalization','Expandable adapters, not shared-weight plasticity',
                           'Compare independently trained models and no-reuse baselines before promotion']}
    cm.export(checkpoint,meta={
        'report':str(report),'qualified':all(m['train']['qualified'] for m in measurements),
        'strict_source_provenance':bool(strict_disjoint),
        'source_fingerprints':sorted(prior_fingerprints.union(new_fingerprints)) if strict_disjoint else []})
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    tr=sub.add_parser('train')
    source=tr.add_mutually_exclusive_group(required=True)
    source.add_argument('--base')
    source.add_argument('--resume')
    tr.add_argument('--manifest',required=True)
    tr.add_argument('--checkpoint',required=True)
    tr.add_argument('--report',required=True)
    tr.add_argument('--rank',type=int,default=8)
    tr.add_argument('--readout-rank',type=int,default=None,
                    help='new-model default: min(16,d_model); on resume inherit saved rank; 0 for v1 semantics')
    tr.add_argument('--attention-rank',type=int,default=None,
                    help='opt-in causal adapter; 0 for v1/v2 semantics, 8 to learn contextual binding; resume inherits saved size')
    tr.add_argument('--steps',type=int,default=200)
    tr.add_argument('--batch-size',type=int,default=8)
    tr.add_argument('--reuse',choices=('yes','no'),default='yes')
    tr.add_argument('--seed',type=int,default=42)
    tr.add_argument('--strict-disjoint',action='store_true',
                    help='require source_text in JSONL and reject overlap with previous checkpoint evidence')
    tr.add_argument('--allow-unqualified',action='store_true',help='development only; keep failures out of official release')
    ask=sub.add_parser('ask')
    ask.add_argument('--checkpoint',required=True)
    ask.add_argument('--skill',required=True)
    ask.add_argument('--prompt',required=True)
    ask.add_argument('--max-bytes',type=int,default=40)
    args=p.parse_args()
    if args.command=='train':
        output=run_manifest(args.manifest,args.base,args.checkpoint,args.report,
                            rank=args.rank,reuse=args.reuse=='yes',readout_rank=args.readout_rank,attention_rank=args.attention_rank,steps=args.steps,
                            batch_size=args.batch_size,seed=args.seed,resume=args.resume,
                            strict_disjoint=args.strict_disjoint,
                            allow_unqualified=args.allow_unqualified)
        print(json.dumps({'status':output['status'], 'skills':[x['name'] for x in output['skills']],
                          'source_unchanged':True,'parameters':output['stored_model_parameter_count']}))
    else:
        model=ContinualMentra.restore(args.checkpoint)
        print(model.complete(args.prompt,skill=args.skill,max_bytes=args.max_bytes))

if __name__=='__main__': main()
