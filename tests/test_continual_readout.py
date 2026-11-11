"""Backward compatibility and fail-closed guards on upgraded native adapters."""
from __future__ import annotations
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
import torch
from mentra.model import MentraLM,ModelConfig
from mentra.continual import ContinualMentra,Example,train_current,run_manifest,parameter_digest

class NativeReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(312)
        self.cfg=ModelConfig(context_size=64,n_layers=2,n_heads=4,d_model=32)
        self.base=MentraLM(self.cfg)
        self.train=tuple(Example(f'Who is here {i}? Answer: ','Ada') for i in range(5))
        self.val=tuple(Example(f'Who visits {i}? Answer: ','Ada') for i in range(2))

    def test_small_native_hidden_size_uses_valid_default_decoder_rank(self):
        tiny=MentraLM(ModelConfig(context_size=32,n_layers=1,n_heads=4,d_model=8))
        learner=ContinualMentra(tiny,rank=4)
        self.assertEqual(learner.readout_rank,8)
        learner.add_skill('first')
        self.assertEqual(learner.skills[0].readout[0].out_features,8)

    def test_zero_initialized_readout_does_not_change_initial_predictions(self):
        native=ContinualMentra(self.base,rank=4,readout_rank=0)
        rich=ContinualMentra(MentraLM(self.cfg),rank=4,readout_rank=8)
        rich.native.load_state_dict(native.native.state_dict())
        native.add_skill('same');rich.add_skill('same')
        tokens=torch.tensor([[65,66,67]],dtype=torch.long)
        self.assertTrue(torch.equal(native(tokens,'base'),rich(tokens,'base')))
        self.assertTrue(torch.allclose(native(tokens,'same'),rich(tokens,'same'),atol=0,rtol=0))
        self.assertEqual(rich.skills[0].readout[1].weight.abs().sum().item(),0)

    def test_training_updates_new_output_projection_without_touching_old(self):
        m=ContinualMentra(self.base,rank=4,readout_rank=8)
        m.add_skill('old')
        train_current(m,'old',self.train,self.val,steps=8,batch_size=4,eval_every=4)
        basehash=m.base_hash
        earlierhash=parameter_digest(m.skills[0].parameters())
        previous=torch.tensor([[65,66,67]],dtype=torch.long)
        old_logits=m(previous,'old').detach().clone()
        m.add_skill('new')
        initial=parameter_digest(m.skills[1].readout.parameters())
        train_current(m,'new',self.train,self.val,steps=8,batch_size=4,eval_every=4)
        self.assertNotEqual(initial,parameter_digest(m.skills[1].readout.parameters()))
        self.assertEqual(basehash,m.base_hash)
        self.assertEqual(earlierhash,parameter_digest(m.skills[0].parameters()))
        self.assertTrue(torch.equal(old_logits,m(previous,'old')))

    def test_restore_existing_v1_checkpoint_without_new_decoder(self):
        m=ContinualMentra(self.base,rank=4,readout_rank=0)
        m.add_skill('original')
        train_current(m,'original',self.train,self.val,steps=3,batch_size=3,eval_every=2)
        tokens=torch.tensor([[66,67,68]],dtype=torch.long)
        result=m(tokens,'original').detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'old.pt'
            m.export(path,meta={'qualified':True})
            payload=torch.load(path,weights_only=True)
            payload['schema']='mentra-modular-continual-v1'
            del payload['readout_rank']
            torch.save(payload,path)
            restored=ContinualMentra.restore(path)
            self.assertEqual(restored.readout_rank,0)
            self.assertTrue(torch.equal(result,restored(tokens,'original')))
            restored.add_skill('next')
            self.assertIsNone(restored.skills[1].readout)

    def test_resume_v1_qualified_checkpoint_inherits_legacy_head_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=ContinualMentra(self.base,rank=4,readout_rank=0)
            m.add_skill('old');m.seal_skill('old')
            path=root/'legacy.pt'
            m.export(path,meta={'qualified':True})
            payload=torch.load(path,weights_only=True)
            payload['schema']='mentra-modular-continual-v1'
            del payload['readout_rank']
            torch.save(payload,path)
            self._files(root)
            result=run_manifest(root/'manifest.json',None,root/'new.pt',root/'new.json',
                                resume=path,rank=4,steps=1,batch_size=2,
                                allow_unqualified=True)
            self.assertEqual(result['readout_rank'],0)
            self.assertEqual(ContinualMentra.restore(root/'new.pt').readout_rank,0)

    def test_resume_rejects_previous_unqualified_checkpoint_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=ContinualMentra(self.base,rank=4,readout_rank=8)
            m.add_skill('bad')
            m.seal_skill('bad')
            m.export(root/'unqualified.pt',meta={'qualified':False})
            self._files(root)
            with self.assertRaisesRegex(ValueError,'REFUSE_RESUME_OF_UNQUALIFIED'):
                run_manifest(root/'manifest.json',None,root/'new.pt',root/'new.json',
                             resume=root/'unqualified.pt',rank=4,readout_rank=8,
                             steps=1,batch_size=2)
            self.assertFalse((root/'new.pt').exists())

    def _files(self,root):
        for k in ('train','val','test'):
            (root/(k+'.jsonl')).write_text(json.dumps({'prompt':k+' says: ','answer':'Ada'})+'\n')
        (root/'manifest.json').write_text(json.dumps({'skills':[
            {'name':'next','train':'train.jsonl','val':'val.jsonl','test':'test.jsonl'}]}))

    def test_refuse_outside_manifest_dataset_even_with_allow_unqualified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data';root.mkdir()
            self._files(root)
            basefile=root/'base.pt'
            torch.save({'tokenizer':'utf8-bytes-v1','config':asdict(self.cfg),
                        'model':self.base.state_dict()},basefile)
            spec=json.loads((root/'manifest.json').read_text())
            spec['skills'][0]['train']='../outside.jsonl'
            (root/'manifest.json').write_text(json.dumps(spec))
            (root.parent/'outside.jsonl').write_text(json.dumps({'prompt':'X','answer':'Y'})+'\n')
            with self.assertRaisesRegex(ValueError,'UNSAFE_DATASET_PATH'):
                run_manifest(root/'manifest.json',basefile,root/'new.pt',root/'new.json',
                             rank=4,readout_rank=8,steps=1,batch_size=1,
                             allow_unqualified=True)
            self.assertFalse((root/'new.pt').exists())

if __name__=='__main__':unittest.main()
