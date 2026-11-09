"""Content-addressed, no-example concept DAG for CPU-only synthetic research.

A source concept is represented once by its learned sufficient-statistic state.
A derived concept stores a short two-input Boolean operator and references to
prior concepts by immutable content hash. The graph NEVER embeds recursively
copied ancestor models or a table of observed input/label examples.

This is an engineering feasibility prototype for a *finite Boolean grammar*,
not a neural memory, natural-language semantics, or causal understanding.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
import json

from mentra.concept_beliefs import _check_features
from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer


def _digest(record: dict) -> str:
    return sha256(json.dumps(record, sort_keys=True, allow_nan=False,
                             separators=(',',':')).encode()).hexdigest()


class ConceptRegistry:
    """Append-only DAG, each concept belief stored exactly once by identity."""
    FORMAT = 'MENTRA_COMPACT_CONTENT_ADDRESSED_CONCEPT_DAG_V1'

    def __init__(self, features:tuple[str,...]):
        if not isinstance(features, tuple) or not 2 <= len(features) <= 8 or any(
            type(v) is not str or not v.isidentifier() for v in features) or len(set(features))!=len(features):
            raise ValueError('INVALID_PROPERTY_VOCABULARY')
        self.features=features
        self._records={} # name -> {'data':..., 'sha256':...}
        self._source_models={}

    def _append(self, data):
        name=data['name']
        if name in self._records or any(name==x for x in self.features):
            raise ValueError('DUPLICATE_OR_SHADOWED_CONCEPT')
        if type(name) is not str or not name.isidentifier():
            raise ValueError('INVALID_CONCEPT_IDENTIFIER')
        h=_digest(data)
        self._records[name]={'sha256':h,'data':deepcopy(data)}
        return h

    def add_source(self, model: EvolvingConcept):
        if not isinstance(model,EvolvingConcept):
            raise TypeError('SOURCE_MUST_BE_LEARNED_CONCEPT')
        if model._composer.feature_names != self.features:
            raise ValueError('SOURCE_FEATURE_MISMATCH')
        if model.define()['status'] not in ('PROVISIONAL_COMPOSED_DEFINITION','PROVISIONAL_DEFINITION'):
            raise ValueError('SOURCE_HAS_NO_USABLE_DEFINITION')
        state=deepcopy(model.export_belief())
        frozen=EvolvingConcept.from_belief(state)
        payload={'name':frozen._composer.name,'kind':'source','evidence':state,
                 'features':list(self.features),'references':{}}
        h=self._append(payload)
        self._source_models[payload['name']]=frozen
        return h

    def names(self):
        return tuple(self._records) # insertion order preserves topological order

    def sha(self,name):
        return self._records[name]['sha256']

    def _check(self,name):
        if name not in self._records:
            raise KeyError('UNKNOWN_CONCEPT_REFERENCE')
        entry=self._records[name]
        if entry['sha256']!=_digest(entry['data']):
            raise RuntimeError('MUTATED_CONTENT_ADDRESSED_NODE')
        for dep,digest in entry['data']['references'].items():
            if dep not in self._records or self.sha(dep)!=digest:
                raise RuntimeError('MISSING_OR_MODIFIED_CONCEPT_DEPENDENCY')

    def verify(self):
        for name in self.names():self._check(name)
        return True

    def _resolve(self,token:str,x:tuple[bool,...],checked):
        if token.startswith('feature:'):
            s=token.partition(':')[2]
            if not s.isdigit() or str(int(s))!=s or int(s) not in range(len(self.features)):
                raise ValueError('INVALID_PROPERTY_REFERENCE')
            return x[int(s)]
        if not token.startswith('concept:'):
            raise ValueError('INVALID_CONCEPT_REFERENCE')
        return self._predict(token.partition(':')[2],x,checked)

    def _predict(self,name,x,checked):
        if name not in self._records:
            raise KeyError('UNKNOWN_CONCEPT_REFERENCE')
        entry=self._records[name]['data']
        if entry['kind']=='source':
            result=self._source_models[name].predict(x)
            if type(result) is not bool:
                raise RuntimeError('SOURCE_CANNOT_PREDICT')
            return result
        left,right=entry['inputs']
        a=self._resolve(left,x,checked)
        b=self._resolve(right,x,checked)
        return entry['operator'][int(a)*2+int(b)]

    def predict(self,name,x):
        _check_features(x,len(self.features))
        # Graph integrity verified at the teacher-update and freeze boundaries.
        return self._predict(name,x,None)

    def add_composite(self,learner:'DAGConceptLearner'):
        if not isinstance(learner,DAGConceptLearner) or learner.registry is not self:
            raise TypeError('UNTRUSTED_OR_FOREIGN_CONCEPT_LEARNER')
        chosen,status=learner._select()
        if status!='SUPPORTED_RELATION' or chosen is None:
            raise ValueError('CONCEPT_UNSUPPORTED_CANNOT_BE_FROZEN')
        self.verify()
        i,j,rule=chosen
        left,right=learner._tokens[i],learner._tokens[j]
        refs={t.partition(':')[2]:self.sha(t.partition(':')[2])
              for t in (left,right) if t.startswith('concept:')}
        operator=[rule.predict((a,b)) for a,b in product((False,True),repeat=2)]
        body={'name':learner.name,'kind':'composite','inputs':[left,right],
              'operator':operator,'references':refs,
              'evidence':{f'{i}:{j}':engine.export_belief()
                          for (i,j),engine in learner._candidates.items()},
              'observations':learner.observations,
              'features':list(self.features)}
        return self._append(body)

    def summary(self):
        return {'node_count':len(self._records),
                'source_count':sum(x['data']['kind']=='source' for x in self._records.values()),
                'composite_count':sum(x['data']['kind']=='composite' for x in self._records.values()),
                'stored_raw_example_rows':0,
                'source_ancestry_deduplicated':True,
                'total_json_bytes':len(json.dumps(self.export_snapshot(),sort_keys=True))}

    def export_snapshot(self):
        self.verify()
        return {'format':self.FORMAT,'features':list(self.features),
                'nodes':[deepcopy(entry) for entry in self._records.values()]}

    @classmethod
    def from_snapshot(cls,row):
        if not isinstance(row,dict) or set(row)!={'format','features','nodes'} or row['format']!=cls.FORMAT:
            raise ValueError('INVALID_CONCEPT_DAG_STATE')
        registry=cls(tuple(row['features']))
        if not isinstance(row['nodes'],list):raise ValueError('INVALID_CONCEPT_NODE_LIST')
        for entry in row['nodes']:
            if (not isinstance(entry,dict) or set(entry)!={'sha256','data'} or
                    not isinstance(entry['data'],dict) or _digest(entry['data'])!=entry['sha256']):
                raise ValueError('CORRUPTED_NODE_HASH')
            data=entry['data'];name=data.get('name')
            if data.get('features')!=list(registry.features):raise ValueError('NODE_SCHEMA_MISMATCH')
            for dep,hashvalue in data.get('references',{}).items():
                if dep not in registry._records or registry.sha(dep)!=hashvalue:
                    raise ValueError('DANGLING_OR_CYCLIC_CONCEPT_REFERENCE')
            if data.get('kind')=='source':
                frozen=EvolvingConcept.from_belief(data['evidence'])
                if frozen._composer.name!=name or frozen._composer.feature_names!=registry.features:
                    raise ValueError('INVALID_SOURCE_MODEL_BELIEF')
                if frozen.define()['status'] not in ('PROVISIONAL_COMPOSED_DEFINITION','PROVISIONAL_DEFINITION'):
                    raise ValueError('UNSUPPORTED_SAVED_SOURCE_CONCEPT')
                registry._source_models[name]=frozen
            elif data.get('kind')=='composite':
                t=data.get('inputs');v=data.get('operator')
                if (not isinstance(t,list) or len(t)!=2 or not isinstance(v,list) or
                        len(v)!=4 or any(type(z) is not bool for z in v)):
                    raise ValueError('MALFORMED_COMPOSITE_NODE')
                for token in t:
                    if token.startswith('concept:') and token.partition(':')[2] not in registry._records:
                        raise ValueError('UNKNOWN_SOURCE_NODE')
                    if token.startswith('feature:'):
                        registry._resolve(token,tuple([False]*len(registry.features)),None)
                    if not token.startswith(('concept:','feature:')):
                        raise ValueError('UNSUPPORTED_INPUT_TOKEN')
                used_refs={token.partition(':')[2]:registry.sha(token.partition(':')[2])
                           for token in t if token.startswith('concept:')}
                if used_refs!=data.get('references'):
                    raise ValueError('MISSING_OR_EXTRA_SOURCE_DEPENDENCIES')
                # Detect forged operators even if someone recalculates the
                # unkeyed content hash. Infer its claimed truth-table output
                # from the saved sufficient statistics, not the claimed bits.
                tokens=tuple(f'feature:{i}' for i in range(len(registry.features)))+tuple(
                    f'concept:{n}' for n in registry.names())
                if not isinstance(data.get('evidence'),dict) or not isinstance(data.get('observations'),int):
                    raise ValueError('MALFORMED_CONCEPT_EVIDENCE')
                expected={f'{i}:{j}' for i,j in combinations(range(len(tokens)),2)}
                if set(data['evidence'])!=expected:
                    raise ValueError('INCOMPLETE_CONCEPT_EVIDENCE')
                idx0,idx1=(tokens.index(token) for token in t)
                pair_key=f'{idx0}:{idx1}'
                if pair_key not in data['evidence']:
                    raise ValueError('REVERSED_OR_UNKNOWN_CONCEPT_PAIR')
                for evidence in data['evidence'].values():
                    restored=StreamingConceptComposer.from_belief(evidence)
                    if (restored.observations!=data['observations'] or
                        restored.feature_names!=('left','right') or
                        restored.max_arity!=2 or restored.corrections!=0):
                        raise ValueError('MALFORMED_EVIDENCE_COUNTERS')
                rule=StreamingConceptComposer.from_belief(data['evidence'][pair_key]).candidate()
                if rule is None or [rule.predict(bits) for bits in product((False,True),repeat=2)]!=v:
                    raise ValueError('SEMANTIC_OPERATOR_NOT_SUPPORTED_BY_EVIDENCE')
            else:raise ValueError('UNKNOWN_NODE_KIND')
            registry._append(data)
        registry.verify()
        return registry


class DAGConceptLearner:
    """Search raw and learned graph nodes; remember counts, not examples."""
    def __init__(self,name:str,registry:ConceptRegistry):
        if not isinstance(registry,ConceptRegistry) or type(name) is not str or not name.isidentifier():
            raise ValueError('BAD_COMPOSITE_LEARNER')
        registry.verify()
        if name in registry.names():raise ValueError('TARGET_ALREADY_LEARNED')
        self.name=name;self.registry=registry
        self._dependencies={n:registry.sha(n) for n in registry.names()}
        self._tokens=tuple(f'feature:{i}' for i in range(len(registry.features)))+tuple(
            f'concept:{name}' for name in registry.names())
        self._candidates={(i,j):StreamingConceptComposer(name,('left','right'),
                     max_arity=2,min_context_support=2,min_observations=24)
                     for i,j in combinations(range(len(self._tokens)),2)}
        self.observations=0;self._cached=None

    def _check_deps(self):
        if {n:self.registry.sha(n) for n in self._dependencies} != self._dependencies:
            raise RuntimeError('SOURCE_VERSION_DRIFT')
        self.registry.verify()

    def _values(self,x):
        return tuple(self.registry._resolve(token,x,None) for token in self._tokens)

    def observe(self,x,label):
        _check_features(x,len(self.registry.features))
        if type(label) is not bool:raise TypeError('INVALID_TEACHER_OUTCOME')
        self._check_deps()
        values=self._values(x)
        for (i,j),candidate in self._candidates.items():
            candidate.observe((values[i],values[j]),label)
        self.observations+=1;self._cached=None

    def _select(self):
        if self._cached is not None:return self._cached
        self._check_deps()
        candidates=[(i,j,c.candidate()) for (i,j),c in self._candidates.items()]
        viable=[(i,j,r) for i,j,r in candidates if r is not None]
        if not viable:
            self._cached=(None,'NO_SUPPORTED_RELATION');return self._cached
        domain=tuple(product((False,True),repeat=len(self.registry.features)))
        # Finite-domain unlabeled agreement check, intentionally not scalable.
        projected=tuple(self._values(x) for x in domain)
        reference=None
        for i,j,rule in viable:
            guess=tuple(rule.predict((v[i],v[j])) for v in projected)
            if reference is None:reference=guess
            elif guess!=reference:
                self._cached=(None,'AMBIGUOUS_COMPETING_RELATIONS')
                return self._cached
        winner=min(viable,key=lambda obj:(len(obj[2].clauses),self._tokens[obj[0]],self._tokens[obj[1]]))
        self._cached=(winner,'SUPPORTED_RELATION');return self._cached

    def predict(self,x):
        _check_features(x,len(self.registry.features))
        winner,status=self._select()
        if winner is None:return None
        i,j,rule=winner
        v=self._values(x)
        return rule.predict((v[i],v[j]))

    def define(self):
        winner,status=self._select()
        result={'name':self.name,'status':status,'provisional':True,
                'observations':self.observations,'stored_example_rows':0}
        if winner is not None:
            i,j,rule=winner
            result['inputs']=[self._tokens[i],self._tokens[j]]
            result['expression']=rule.structure()
            result['source_hashes']={n:self.registry.sha(n) for n in self._dependencies}
        return result

    def correct(self,*_args,**_kwargs):
        raise RuntimeError('NO_EVENT_PROVENANCE_FOR_TEACHER_CORRECTION')

    def summary(self):
        return {'name':self.name,'observations':self.observations,
                'source_candidate_count':len(self._dependencies),
                'candidate_pairs':len(self._candidates),
                'count_slots':sum(c.scalar_count_slots for c in self._candidates.values()),
                'stored_raw_example_rows':0}
