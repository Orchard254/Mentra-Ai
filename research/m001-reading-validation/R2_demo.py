from pathlib import Path
import json
from mentra.memory.continual import ReadingMemory
from mentra.memory.patterns import PatternComparator
from mentra.memory.evidence import EvidenceReader

path=Path('/mnt/data/mentra_m001_r2_local/demo.sqlite')
path.unlink(missing_ok=True)
m=ReadingMemory(path)
m.read('# Farm notes\nThe cow eats grass. The goat eats grass. The goat is near an animal poster.', 'farm', purpose='compare animal feeding facts')
m.read('Grass is eaten by the cow. The cow does not eat grass. The cow follows the goat. The goat follows the cow.', 'witness', purpose='look for contradictions and roles')
m.read('The poster says "the goat is an animal". Is the goat an animal?', 'poster',purpose='distinguish mentions')
res=PatternComparator(path).compare(max_examples=40)
assert res['counts_by_reason']['contradiction']>=1
assert res['counts_by_reason']['same_source_claim']>=1
assert res['counts_by_reason']['reversed_roles']>=1
assert res['counts_by_reason']['shared_relation_object']>=1
queries={q:EvidenceReader(path).ask(q) for q in ['Does cow eat grass?','Is goat an animal?']}
output={'patterns':res,'questions':queries}
Path('/mnt/data/mentra_m001_r2_local/DEMO.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
print(json.dumps({'observations':res['observations_compared'],'candidate_pairs':res['candidate_pairs'],'reason_counts':res['counts_by_reason'],'query_status':{q:a['status'] for q,a in queries.items()}},indent=2))