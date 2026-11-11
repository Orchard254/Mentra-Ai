"""V53 development-only graph topology and single-error detection tests."""
import unittest, random
from mentra.active_cycle_v53 import plan_cycle_queries, CyclePlanError

BASE=tuple(range(12))
def row(i):
    r=list(BASE)
    random.Random('v53synthetic|'+str(i)).shuffle(r)
    return tuple(r)

def sample(edges,*,channel=0):
    rows={n:row(n) for a,b in edges for n in (a,b)}
    b=row(9000);a=list(b);a[0],a[1]=a[1],a[0];a=tuple(a)
    t=((b,a,b,channel),)
    f=tuple((rows[x],rows[y],channel,int(((x*19+11)%7)%2==((y*19+11)%7)%2)) for x,y in edges)
    return t,f

def is_consistent(transitions,feedback):
    from collections import deque,defaultdict
    g=defaultdict(list)
    for b,a,c,j in transitions:
        for k in range(4):
            g[k,b].append((a,int(j==k)))
            g[k,a].append((b,int(j==k)))
    for a,b,j,same in feedback:
        x=1-same;g[j,a].append((b,x));g[j,b].append((a,x))
    seen={}
    for start in list(g):
        if start in seen:continue
        seen[start]=0;todo=deque([start])
        while todo:
            u=todo.popleft()
            for v,w in g[u]:
                dest=(u[0],v);bit=seen[u]^w
                if dest in seen and seen[dest]!=bit:return False
                if dest not in seen:seen[dest]=bit;todo.append(dest)
    return True

class CyclePlannerTests(unittest.TestCase):
    def assert_complete_detection(self,edges):
        t,f=sample(edges)
        p=plan_cycle_queries(t,f)
        self.assertEqual(len(p.bridge_indices)+len(p.cycle_indices),len(f))
        truth={x:(x%2) for ab in edges for x in ab}
        ids={row(x):x for x in truth}
        clean=tuple((a,b,j,int(truth[ids[a]]==truth[ids[b]])) for a,b,j,_ in f)
        extra=tuple((a,b,j,int(truth[ids[a]]==truth[ids[b]])) for a,b,j in p.queries)
        self.assertTrue(is_consistent(t,clean+extra))
        for i,(a,b,j,e) in enumerate(clean):
            bad=list(clean);bad[i]=(a,b,j,1-e)
            self.assertFalse(is_consistent(t,tuple(bad)+extra),f'missed original edge {i}')
        for i,(a,b,j,e) in enumerate(extra):
            bad=list(extra);bad[i]=(a,b,j,1-e)
            self.assertFalse(is_consistent(t,clean+tuple(bad)),f'missed challenge edge {i}')
        altered=tuple((a,b,j,1-e) for a,b,j,e in f)
        self.assertEqual(p,plan_cycle_queries(t,altered))
        return p
    def test_path_replaces_twelve_repeats_with_one_cycle(self):
        p=self.assert_complete_detection([(i,i+1) for i in range(12)])
        self.assertEqual(len(p.bridge_indices),12)
        self.assertEqual(p.extra_verifier_bits_required,1)
        self.assertEqual(p.original_claim_repeats,0)
    def test_star_six_bridges_three_extra(self):
        p=self.assert_complete_detection([(0,i) for i in range(1,7)])
        self.assertEqual(p.extra_verifier_bits_required,3)
        self.assertEqual(p.original_claim_repeats,0)
    def test_disconnected_pairs_require_three_identical_claims(self):
        p=self.assert_complete_detection([(0,1),(2,3),(4,5)])
        self.assertEqual(p.extra_verifier_bits_required,3)
        self.assertEqual(p.original_claim_repeats,3)
    def test_cycle_needs_no_additional_evidence(self):
        p=self.assert_complete_detection([(0,1),(1,2),(2,0)])
        self.assertEqual(p.extra_verifier_bits_required,0)
        self.assertEqual(p.bridge_indices,())
    def test_parallel_edges_not_bridges(self):
        p=self.assert_complete_detection([(0,1),(0,1)])
        self.assertEqual(p.extra_verifier_bits_required,0)
    def test_branching_tree_odd_leaves(self):
        p=self.assert_complete_detection([(0,1),(0,2),(0,3),(3,4),(3,5)])
        self.assertEqual(p.extra_verifier_bits_required,2)
    def test_one_wrong_bit_always_detected_on_random_trees(self):
        for seed in range(120):
            rng=random.Random(seed)
            length=rng.randint(2,30)
            edges=[(i,rng.randrange(i)) for i in range(1,length)]
            rng.shuffle(edges)
            with self.subTest(seed=seed):
                p=self.assert_complete_detection(edges)
                self.assertLessEqual(p.extra_verifier_bits_required,len(edges))
    def test_random_mixed_cycle_multigraphs(self):
        for seed in range(80):
            rng=random.Random('mixed'+str(seed))
            n=rng.randint(3,22)
            edges=[(i,rng.randrange(i)) for i in range(1,n)]
            for _ in range(rng.randint(0,15)):
                a,b=rng.sample(range(n),2);edges.append((a,b))
            rng.shuffle(edges)
            with self.subTest(seed=seed):
                self.assert_complete_detection(edges)
    def test_bad_records_fail_closed(self):
        t,f=sample([(0,1)])
        for bad in (((row(0),row(1),0,True),), ((row(0),row(1),0,2),),((row(0),row(1),9,0),)):
            with self.assertRaises(CyclePlanError):plan_cycle_queries(t,bad)
        b,a,c,j=t[0]
        with self.assertRaises(CyclePlanError):plan_cycle_queries(((b,a,a,j),),f)

if __name__=='__main__':unittest.main()
