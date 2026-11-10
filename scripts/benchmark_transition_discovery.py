"""Development-only exhaustive 5-state rule-family discovery evaluation.

This is synthetic hypothesis-space enumeration, not a learned language model.
A query supplies a full outgoing-neighbor set. Cost = teacher queries + CPU.
"""
from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mentra.transition_family_discovery import hypothesis_space, discover_with_queries


def run(n_states=5):
    space = hypothesis_space(n_states)
    records = []
    starts = {}
    for strategy in ('adaptive', 'fixed'):
        starts[strategy] = time.perf_counter()
        for index, model in enumerate(space):
            for stop_at in ('family', 'exact'):
                result = discover_with_queries(lambda state: model.outgoing[state],
                                               n_states=n_states,
                                               strategy=strategy,
                                               stop_at=stop_at)
                if stop_at == 'family':
                    assert result.discovery.identified_family == model.family
                else:
                    assert result.discovery.exact_outgoing == model.outgoing
                records.append({
                    'model_index': index, 'family': model.family,
                    'strategy': strategy, 'goal': stop_at,
                    'queries': result.queries_used,
                    'identified_family': result.discovery.identified_family,
                    'candidate_history': result.candidate_history,
                })
        starts[strategy] = time.perf_counter() - starts[strategy]
    summary = {}
    for strategy in ('adaptive', 'fixed'):
        by_group = defaultdict(list)
        for r in records:
            if r['strategy'] == strategy:
                by_group[(r['family'], r['goal'])].append(r['queries'])
        summary[strategy] = {
            'elapsed_seconds': round(starts[strategy], 5),
            'family_goal': {
                f'{family}:{goal}': {
                    'count':len(xs), 'mean_queries':round(statistics.mean(xs), 5),
                    'max_queries':max(xs), 'min_queries':min(xs),
                    'histogram': dict(sorted((str(k),v) for k,v in __import__('collections').Counter(xs).items())),
                }
                for (family, goal), xs in sorted(by_group.items())
            },
        }
    for strategy in ('adaptive', 'fixed'):
        summary[strategy]['balanced_family_mean_queries'] = {
            goal: round(statistics.mean(summary[strategy]['family_goal'][f'{family}:{goal}']['mean_queries']
                                        for family in ('cycle','path','branching')),5)
            for goal in ('family','exact')
        }
    return {'experiment':'exhaustive_5_state_family_discovery_dev',
            'hypothesis_count':len(space),
            'family_definition':'cycle/path/outward_rooted_branching_tree',
            'oracle':'complete_outgoing_set_for_queried_state',
            'prior':'uniform_per_consistent_model_for_adaptive_selection',
            'python':platform.python_version(),
            'n_states':n_states, 'summary':summary,
            'records':records}


def main():
    data = run()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'transition_discovery_dev_results.json'
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print('Models',data['hypothesis_count'],'Results',len(data['records']))
    for policy, summary in data['summary'].items():
        print(policy,'elapsed_s',summary['elapsed_seconds'])
        print(' family-balanced means',summary['balanced_family_mean_queries'])
        for famgoal, metrics in summary['family_goal'].items():
            print(' ',famgoal,'mean',metrics['mean_queries'],'hist',metrics['histogram'])
    print('Saved',out)


if __name__=='__main__':
    main()
