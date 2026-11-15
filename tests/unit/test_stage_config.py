import json
from pathlib import Path

import pytest

from mentra.curriculum.academy import Curriculum

ROOT=Path(__file__).resolve().parents[2]


def test_example_and_arbitrary_names_and_epochs(tmp_path):
    raw=json.loads((ROOT/'curriculum.json').read_text())
    names=['pp1','grade1','grade2','grade3'];old=[s['name'] for s in raw['stages']]
    mapping=dict(zip(old,names))
    for stage in raw['stages']:
        stage['name']=mapping[stage['name']];stage['replay_from']=[mapping[n] for n in stage['replay_from']]
        stage['gate']['max_retention_regression']=.25
    p=tmp_path/'curriculum.json';p.write_text(json.dumps(raw));c=Curriculum.load(p)
    assert [s.name for s in c.stages]==names and c.stages[2].epochs==2
    assert not c.stages[2].optimizer_reset
    assert c.options(c.stages[0],10).learning_rate==3e-4


@pytest.mark.parametrize('mutation',['future','duplicate','budget','retention','negative','unsafe'])
def test_invalid_stage_config_rejected(tmp_path,mutation):
    raw=json.loads((ROOT/'curriculum.json').read_text());s=raw['stages'][0]
    if mutation=='future':s.update(replay_fraction=.15,replay_from=['paragraphs'])
    if mutation=='duplicate':raw['stages'][1]['name']='letters'
    if mutation=='budget':s['epochs']=1
    if mutation=='retention':s['gate']['max_retention_regression']={'stories':.1}
    if mutation=='negative':s['learning_rate_scale']=-1
    if mutation=='unsafe':s['name']='../escape'
    p=tmp_path/'config.json';p.write_text(json.dumps(raw))
    with pytest.raises(ValueError):Curriculum.load(p)
