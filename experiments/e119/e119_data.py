"""E119 independent relationship facts and task-transfer prompts.

These are author-specified facts; supervised values are taught explicitly.
No linguistic understanding is presumed, and many relations are simplified.
"""
from __future__ import annotations
import hashlib, json, re

# (entity, action third-person form, object part). Some are simplified conventional associations.
FACTS = [
('bird','flies','wings'),('fish','swims','fins'),('knife','cuts','blade'),
('scissors','cut','blades'),('bee','buzzes','wings'),('butterfly','flutters','wings'),
('duck','swims','feathers'),('eagle','soars','wings'),('owl','hoots','feathers'),
('frog','jumps','legs'),('horse','gallops','hooves'),('cat','purrs','whiskers'),
('dog','barks','tail'),('cow','moos','horns'),('sheep','bleats','wool'),
('goat','bleats','horns'),('snake','slithers','scales'),('turtle','crawls','shell'),
('dolphin','swims','flippers'),('shark','swims','fins'),('whale','dives','flippers'),
('rabbit','hops','ears'),('lion','roars','mane'),('elephant','trumpets','trunk'),
('monkey','climbs','tail'),('spider','spins','legs'),('ant','marches','antennae'),
('mosquito','buzzes','wings'),('broom','sweeps','bristles'),('needle','sews','eye'),
('hammer','strikes','head'),('saw','cuts','teeth'),('axe','chops','blade'),
('brush','paints','bristles'),('pencil','writes','graphite'),('pen','writes','ink'),
('eraser','rubs','rubber'),('clock','ticks','hands'),('bell','rings','clapper'),
('drum','beats','sticks'),('camera','photographs','lens'),('phone','calls','screen'),
('fan','spins','blades'),('car','drives','wheels'),('bicycle','pedals','wheels'),
('train','travels','tracks'),('airplane','flies','wings'),('boat','sails','hull'),
('ship','sails','deck'),('submarine','dives','propeller'),('rocket','launches','engine'),
('key','unlocks','teeth'),('lock','secures','bolt'),('shovel','digs','blade'),
('rake','gathers','tines'),('spoon','scoops','bowl'),('fork','pierces','prongs'),
('lamp','shines','bulb'),('torch','illuminates','bulb'),('computer','computes','processor'),
]
RELATIONS=('action','part')
ENTITIES=tuple(e for e,a,p in FACTS)
VALUES=tuple(sorted({w for _,a,p in FACTS for w in (a,p)}))
FACT_MAP={(e,'action'):a for e,a,p in FACTS} | {(e,'part'):p for e,a,p in FACTS}

# Eight previously unseen relationship edges, not just unseen prompts. None may be trained.
UNKNOWN_EDGES = set((e,'part') for e in ('owl','rabbit','whale','drum','rocket','eraser','fork','lock'))
# Stage B cannot see these entities; Stage A has their action but not their part facts.
ELIGIBLE=tuple(e for e in ENTITIES if (e,'part') not in UNKNOWN_EDGES)
ORDER=tuple(sorted(ELIGIBLE,key=lambda s:hashlib.sha256(('e119_tasks_20261114:'+s).encode()).hexdigest()))
PROMPT_TRAIN=ORDER[:30]
PROMPT_DEV=ORDER[30:38]
PROMPT_TEST=ORDER[38:]

TEMPLATES={
 'train':{
  'action': ('What action goes with the {entity}? [MASK]',
             'The {entity} usually [MASK].',
             'For {entity}, give the action: [MASK].',
             'Fill in the action fact for {entity}: [MASK].'),
  'part': ('What part belongs to the {entity}? [MASK]',
           'A {entity} has [MASK].',
           'For {entity}, give the part: [MASK].',
           'Fill in the component fact for {entity}: [MASK].'),
 },
 'dev':{
  'action':('Tell me what the {entity} does: [MASK].', 'The activity of {entity} is [MASK].'),
  'part':('Name a physical piece of {entity}: [MASK].', 'A feature of {entity} is [MASK].'),
 },
 'paraphrase':{
  'action':('A {entity} is linked to the action [MASK].', 'Describe how a {entity} moves or operates: [MASK].'),
  'part':('An identifiable piece of {entity} is [MASK].', 'Inspect the {entity}; it includes [MASK].'),
 },
 'novel_cue':{
  'action':('Which behavior is associated with {entity}? [MASK].', 'When active, the {entity} performs this activity: [MASK].'),
  'part':('The anatomy or construction of {entity} includes [MASK].', 'A structural feature of {entity} is [MASK].'),
 },
}

def rows(split):
    entities={'train':PROMPT_TRAIN,'dev':PROMPT_DEV,'paraphrase':PROMPT_TEST,'novel_cue':PROMPT_TEST}[split]
    return [dict(entity=e,relation=rel,answer=FACT_MAP[(e,rel)],
                 prompt=t.format(entity=e),split=split)
            for e in entities for rel in RELATIONS for t in TEMPLATES[split][rel]]

def train_facts():return [(e,r,v) for (e,r),v in FACT_MAP.items() if (e,r) not in UNKNOWN_EDGES]

def fingerprint_data():
    data={'facts':FACTS,'unknown':sorted(UNKNOWN_EDGES),'prompts':TEMPLATES,
          'train':PROMPT_TRAIN,'dev':PROMPT_DEV,'test':PROMPT_TEST}
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def sanity():
    assert len(FACTS)==60 and len(set(ENTITIES))==60
    assert len(UNKNOWN_EDGES)==8
    assert len(ELIGIBLE)==52 and len(PROMPT_TRAIN)==30 and len(PROMPT_DEV)==8 and len(PROMPT_TEST)==14
    assert not set(PROMPT_TRAIN)&set(PROMPT_TEST) and not set(PROMPT_DEV)&set(PROMPT_TEST)
    assert all(re.fullmatch('[a-z]+',w) for triple in FACTS for w in triple)
    assert len(train_facts())==112
    return {s:len(rows(s)) for s in ('train','dev','paraphrase','novel_cue')}