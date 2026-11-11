"""V51 DEV: discover swapped-token pairs and key->pair binding from action records.

No V49 PAIR_CODES, V50 KEY_CODES, physical-pair orientation oracle, or
teacher factor-state labels are used in the discovery algorithm. It assumes
four disjoint two-token swaps, a four-token ordered context key, supplied
identities of four interventions, and pairwise verifier parity feedback.
This is a *symbolic structure-learning baseline*, not neural intelligence.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations, product
import hashlib, json, random
from .verifier_graph_v47 import ParityUnionFind, ContradictoryFeedback, UnidentifiableGraph

FACTOR_COUNT=4


class UnsupportedGrammar(ValueError):
    pass


def _row(x):
    if isinstance(x,(str,bytes)):
        raise UnsupportedGrammar('NOT_A_TOKEN_ROW')
    try:r=tuple(x)
    except TypeError as exc:raise UnsupportedGrammar('NOT_A_TOKEN_ROW') from exc
    if len(r)!=12 or any(type(k) is not int or k<0 or k>=64 for k in r):
        raise UnsupportedGrammar('EXPECTED_12_INTEGER_TOKENS')
    if len(set(r))!=12:raise UnsupportedGrammar('TOKENS_NOT_UNIQUE')
    return r


def infer_swap_pair(before,after,twice):
    b,a,c=map(_row,(before,after,twice))
    if b!=c:raise UnsupportedGrammar('NOT_AN_INVOLUTION')
    if set(b)!=set(a):raise UnsupportedGrammar('CHANGED_TOKEN_VOCABULARY')
    changed=[i for i in range(12) if b[i]!=a[i]]
    if len(changed)!=2:raise UnsupportedGrammar('NOT_SINGLE_PAIR_SWAP')
    i,j=changed
    if a[i]!=b[j] or a[j]!=b[i]:raise UnsupportedGrammar('NOT_ATOMIC_SWAP')
    return tuple(sorted((b[i],b[j])))


def _all_rows(transitions,feedback):
    for b,a,c,_ in transitions:
        yield _row(b);yield _row(a);yield _row(c)
    for a,b,_,_ in feedback:
        yield _row(a);yield _row(b)


def _anchor_rows(transitions,feedback):
    graphs=[ParityUnionFind() for _ in range(FACTOR_COUNT)]
    for b,a,c,j in transitions:
        if type(j) is not int or j not in range(4):raise UnsupportedGrammar('INVALID_ACTION_ID')
        for channel in range(4):graphs[channel].connect(_row(b),_row(a),int(channel==j))
    for a,b,j,equal in feedback:
        if type(j) is not int or j not in range(4) or type(equal) is not int or equal not in (0,1):
            raise UnsupportedGrammar('BAD_VERIFIER_RECORD')
        graphs[j].connect(_row(a),_row(b),1-equal)
    grouped=[]
    for graph in graphs:
        components=defaultdict(list)
        for v in sorted(graph.parent):
            root,parity=graph.find(v)
            components[root].append((v,parity))
        if not components:raise UnsupportedGrammar('EMPTY_GRAPH')
        main=sorted(components.values(),key=lambda c:(-len(c),min(v for v,_ in c)))[0]
        if len(main)<8:raise UnsupportedGrammar('INSUFFICIENT_GRAPH_COVERAGE')
        orientation=dict(main)[min(v for v,_ in main)]
        grouped.append(tuple((v,parity^orientation) for v,parity in main))
    return tuple(grouped)


@dataclass(frozen=True)
class DiscoveredParser:
    pairs: tuple[tuple[int,int],...]
    key_tokens: tuple[int,...]
    action_to_key_position: tuple[int,...]
    key_to_pair: tuple[tuple[int,int],...]
    physical_sign_flips: tuple[int,...]
    paid_actions: int
    paid_verifier_bits: int
    graph_component_sizes: tuple[int,...]
    key_position_margin: int
    token_bag_sha256: str

    def infer(self,raw):
        row=_row(raw)
        if set(row)!=set(self.key_tokens).union(*(set(p) for p in self.pairs)):
            raise UnsupportedGrammar('UNSEEN_OR_MISSING_CODEBOOK')
        keys=[v for v in row if v in self.key_tokens]
        if len(keys)!=4:raise UnsupportedGrammar('KEY_COUNT_MISMATCH')
        by_key=dict(self.key_to_pair)
        pos={v:i for i,v in enumerate(row)}
        physical=[int(pos[a]>pos[b])^self.physical_sign_flips[p]
                  for p,(a,b) in enumerate(self.pairs)]
        return tuple(physical[by_key[keys[self.action_to_key_position[j]]]] for j in range(4))

    def summary(self):
        return {'learned_pairs':list(map(list,self.pairs)),
                'learned_key_tokens':list(self.key_tokens),
                'action_to_key_position':list(self.action_to_key_position),
                'key_to_pair':dict(self.key_to_pair),
                'physical_sign_flips':list(self.physical_sign_flips),
                'paid_actions':self.paid_actions,'paid_verifier_bits':self.paid_verifier_bits,
                'graph_component_sizes':list(self.graph_component_sizes),
                'key_position_margin':self.key_position_margin,
                'token_bag_sha256':self.token_bag_sha256,
                'trainable_parameters':0,'optimizer_steps':0,
                'privileged_feature_detector_supplied':False,
                'named_intervention_ids_supplied':True,
                'assumed_disjoint_swapped_pairs':True,
                'assumed_ordered_four_token_context_key':True}


def discover(transitions,feedback,*,require_full_budget=True):
    if not isinstance(transitions,(tuple,list)) or not isinstance(feedback,(tuple,list)):
        raise UnsupportedGrammar('BAD_PAID_POOLS')
    if require_full_budget and (len(transitions)!=512 or len(feedback)!=512):
        raise UnsupportedGrammar('WRONG_PAID_BUDGET')
    if len(transitions)<16 or len(feedback)<16:
        raise UnsupportedGrammar('INSUFFICIENT_PAID_EVIDENCE')
    records=[];vocab=None
    for b,a,c,j in transitions:
        if type(j) is not int or j not in range(4):raise UnsupportedGrammar('BAD_ACTION')
        pair=infer_swap_pair(b,a,c)
        b=_row(b)
        if vocab is None:vocab=set(b)
        if set(b)!=vocab:raise UnsupportedGrammar('INCONSISTENT_VOCAB')
        records.append((j,pair,b))
    pairs=tuple(sorted(set(pair for _,pair,_ in records)))
    values={x for pair in pairs for x in pair}
    if len(pairs)!=4 or len(values)!=8:raise UnsupportedGrammar('NONDISJOINT_OR_WRONG_PAIR_COUNT')
    if vocab is None or len(vocab)!=12:raise UnsupportedGrammar('WRONG_VOCAB')
    keys=tuple(sorted(vocab-values))
    if len(keys)!=4:raise UnsupportedGrammar('WRONG_KEY_COUNT')
    for row in _all_rows(transitions,feedback):
        if set(row)!=vocab:raise UnsupportedGrammar('CONFLICTING_OR_UNSEEN_TOKENS')
    index={pair:i for i,pair in enumerate(pairs)}
    slots=[]
    for j,pair,row in records:
        keytuple=tuple(k for k in row if k in keys)
        slots.append((j,index[pair],keytuple))
    cost={}
    for j in range(4):
        for key_pos in range(4):
            hist=defaultdict(Counter)
            for action,pair_id,keyseq in slots:
                if action==j:hist[keyseq[key_pos]][pair_id]+=1
            if set(hist)!=set(keys):
                cost[j,key_pos]=len(records)+1
            else:
                cost[j,key_pos]=sum(sum(hist[k].values())-max(hist[k].values()) for k in hist)
    ranked=sorted((sum(cost[j,m] for j,m in enumerate(order)),order) for order in permutations(range(4)))
    if len(ranked)<2 or ranked[0][0]!=0 or ranked[0][0]==ranked[1][0]:
        raise UnsupportedGrammar('AMBIGUOUS_KEY_LOCATION')
    position=ranked[0][1]
    mapping={}
    for j,pair_id,keyseq in slots:
        key=keyseq[position[j]]
        if key in mapping and mapping[key]!=pair_id:
            raise UnsupportedGrammar('KEY_VALUE_INCONSISTENT')
        mapping[key]=pair_id
    if set(mapping)!=set(keys) or len(set(mapping.values()))!=4:
        raise UnsupportedGrammar('KEY_PAIR_NOT_BIJECTIVE')
    raw_anchors=_anchor_rows(transitions,feedback)
    candidate=[]
    # Fix global sign gauge on pair 0. Remaining 8 possible sign patterns are
    # fitted to EXISTING feedback graph parity; no semantic teacher labels.
    for combo in product((0,1),repeat=3):
        flips=(0,)+combo
        parser=DiscoveredParser(pairs,keys,position,tuple(sorted(mapping.items())),flips,
                                len(transitions),len(feedback),tuple(len(a) for a in raw_anchors),
                                ranked[1][0],hashlib.sha256(json.dumps(sorted(vocab)).encode()).hexdigest())
        total=0
        for j,examples in enumerate(raw_anchors):
            match=sum(parser.infer(row)[j]==bit for row,bit in examples)
            total+=max(match,len(examples)-match)
        candidate.append((total,flips,parser))
    candidate.sort(key=lambda item:(-item[0],item[1]))
    if len(candidate)>1 and candidate[0][0]==candidate[1][0]:
        raise UnsupportedGrammar('PAIR_POLARITY_UNIDENTIFIABLE')
    perfect=sum(len(a) for a in raw_anchors)
    if candidate[0][0]!=perfect:
        raise UnsupportedGrammar('PARITY_GRAPH_PAIR_BINDING_DISAGREES')
    return candidate[0][2]


def relabel_pools(transitions,feedback,seed,*,namespace='A'):
    """Evaluation convenience, applied OUTSIDE discover: unknown codebook permutation.

    Same 12 synthetic tokens map to different random IDs for each seed and
    namespace. The discovery algorithm never calls this or sees the map.
    """
    if type(seed) is not int or seed not in (64701,64702,64703) or namespace not in ('A','B'):
        raise ValueError('DEVELOPMENT_ONLY_CODEBOOK')
    raw=set()
    for b,a,c,j in transitions:raw.update(b)
    if len(raw)!=12:raise ValueError('EXPECTED_12_INPUT_VOCAB')
    random_ids=list(range(1,33));random.Random(f'V51_CODEBOOK|{seed}|{namespace}').shuffle(random_ids)
    mapping=dict(zip(sorted(raw),random_ids[:12]))
    def r(row):return tuple(mapping[v] for v in row)
    return (tuple((r(b),r(a),r(c),j) for b,a,c,j in transitions),
            tuple((r(a),r(b),j,equal) for a,b,j,equal in feedback),mapping)


def development_paid_pools(seed, *, action_count=256, verifier_count=64, namespace='A'):
    """Simulation-side query interface, never called by discover().

    Action policy cycles over GIVEN action IDs. Verifier requests cycle factor
    IDs and select two distinct permitted TRAIN rows uniformly; requests are
    chosen without inspecting their unknown equality answers. The simulator
    then supplies one equality bit per requested pair. Unlike V46's historical
    balanced verifier pool, this policy does NOT stratify by answer.
    """
    if type(seed) is not int or seed not in (64701,64702,64703):
        raise ValueError('ONLY_HISTORICAL_DEVELOPMENT_SEEDS')
    if type(action_count) is not int or action_count not in (64,128,256,512):
        raise ValueError('UNREGISTERED_ACTION_BUDGET')
    if type(verifier_count) is not int or verifier_count not in (16,32,64,128,512):
        raise ValueError('UNREGISTERED_VERIFIER_BUDGET')
    from . import native_verifier_feedback_v46 as teacher
    from .context_binding_v50 import encode_observation
    rows=teacher.examples(seed,'train')
    source_t=teacher.action_triplets(seed,rows,count=action_count)
    observed_t=tuple((encode_observation(b,seed,'train'),
                      encode_observation(a,seed,'train'),
                      encode_observation(c,seed,'train'),j) for b,a,c,j in source_t)
    eligible=[row for row in rows if teacher.allowed(row)]
    rng=random.Random(f'V51_UNBIASED_QUERY|{seed}|{verifier_count}')
    observed_f=[]
    for i in range(verifier_count):
        j=i%4
        a,b=rng.sample(eligible,2)
        # Simulator-only ground truth; the learner sees ONLY the equality bit.
        equal=int(teacher.state(a)[j]==teacher.state(b)[j])
        observed_f.append((encode_observation(a.tokens(),seed,'train'),
                           encode_observation(b.tokens(),seed,'train'),j,equal))
    t,f,mapping=relabel_pools(observed_t,tuple(observed_f),seed,namespace=namespace)
    return t,f,mapping
