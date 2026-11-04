import torch
from argparse import Namespace

from mentra.paraphrase import TEACHING_WORDINGS, TRANSFER_WORDINGS, lessons, score, run
from mentra.qa_data import examples
from mentra.model import MentraLM, ModelConfig
from mentra.tokenizer import ByteTokenizer


def test_question_wordings_split_from_transfer_wordings():
    for skill in ('who','action'):
        assert set(TEACHING_WORDINGS[skill]).isdisjoint(TRANSFER_WORDINGS[skill])


def test_training_pack_uses_only_train_source_sentences():
    splits = examples()
    pools = lessons(splits, 64)
    for skill, items in pools.items():
        assert len(items) > 40
        assert all(e.sentence in {x.sentence for x in splits['train'][skill]} for e in items)
        assert not {e.sentence for e in items}.intersection(e.sentence for e in splits['test'][skill])


def test_evaluation_can_score_unseen_prompt_wordings():
    model = MentraLM(ModelConfig(context_size=64, n_layers=1, n_heads=2, d_model=32))
    scores = score(model, examples()['val'], TRANSFER_WORDINGS, ByteTokenizer(),context=64)
    assert set(scores)=={'who','action'}
    assert len(scores['who'])==2
    assert all(0 <= v <= 1 for d in scores.values() for v in d.values())


def test_tiny_end_to_end(tmp_path):
    from dataclasses import asdict
    model = MentraLM(ModelConfig(context_size=64,n_layers=1,n_heads=2,d_model=32))
    init=tmp_path/'initial.pt'
    torch.save({'config':asdict(model.cfg),'model':model.state_dict(),'tokenizer':'utf8-bytes-v1'},init)
    from mentra.language_data import write_splits
    directory=tmp_path/'data'
    write_splits(directory)
    args=Namespace(init_from=str(init),replay=str(directory/'train.txt'),retention_val=str(directory/'val.txt'),
       output=str(tmp_path/'trained.pt'),report=str(tmp_path/'report.json'),steps=2,batch_size=2,eval_every=1,lr=0.0004,
       threads=1,dataset_seed=1327,seed=51,device='cpu',min_old_accuracy=0.8,max_retention_increase=0.15)
    report=run(args)
    assert (tmp_path/'trained.pt').is_file()
    assert report['best_step'] in (0,1,2)
    assert len(report['final_unseen_question_wording_test'])==2
