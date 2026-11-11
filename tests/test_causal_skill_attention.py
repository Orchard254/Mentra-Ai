"""Native MentraLM causal attention adapter and legacy checkpoint regression."""
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict

import torch
from mentra.model import MentraLM,ModelConfig
from mentra.continual import (ContinualMentra,Example,train_current,
                              run_manifest,parameter_digest)


class CausalSkillAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(917)
        self.cfg=ModelConfig(context_size=64,n_layers=2,n_heads=4,d_model=32)
        self.source=MentraLM(self.cfg)
        self.train=tuple(Example(f'Who is actor {i}? ', 'Ada') for i in range(5))
        self.val=tuple(Example(f'Who is visitor {i}? ', 'Ada') for i in range(3))
        self.probe=torch.tensor([[65,66,67,68]],dtype=torch.long)

    def make(self,attention=8):
        return ContinualMentra(MentraLM(self.cfg),rank=4,readout_rank=8,
                               attention_rank=attention)

    def test_default_unchanged_and_legacy_state_has_no_empty_attention_params(self):
        m=self.make(0)
        m.add_skill('old')
        self.assertEqual(m.attention_rank,0)
        self.assertEqual(len(m.skills[0].attention_qkv),0)
        self.assertFalse(any('attention_' in key for key in m.state_dict()))
        with tempfile.TemporaryDirectory() as tmp:
            original=m(self.probe,'old').detach().clone()
            path=Path(tmp)/'old.pt'
            m.export(path,meta={'qualified':True})
            payload=torch.load(path,weights_only=True)
            payload['schema']='mentra-modular-continual-v2'
            del payload['attention_rank']
            torch.save(payload,path)
            restored=ContinualMentra.restore(path)
            self.assertEqual(restored.attention_rank,0)
            self.assertTrue(torch.equal(original,restored(self.probe,'old')))

    def test_zero_initialized_causal_adapter_is_exact_functional_noop(self):
        base=self.source
        plain=ContinualMentra(base,rank=4,readout_rank=8,attention_rank=0)
        augmented=ContinualMentra(MentraLM(self.cfg),rank=4,
                                  readout_rank=8,attention_rank=8)
        augmented.native.load_state_dict(plain.native.state_dict())
        torch.manual_seed(1717);plain.add_skill('same')
        torch.manual_seed(1717);augmented.add_skill('same')
        self.assertTrue(torch.equal(plain(self.probe,'same'),augmented(self.probe,'same')))
        self.assertEqual(augmented.skills[0].attention_out[0].weight.abs().sum().item(),0)

    def test_attention_weights_learn_without_native_gradients(self):
        m=self.make(8);m.add_skill('actor')
        before=parameter_digest(m.skills[0].attention_out.parameters())
        native_before=m.base_hash
        stats=train_current(m,'actor',self.train,self.val,steps=10,batch_size=4,
                            eval_every=5,seed=25)
        self.assertNotEqual(before,parameter_digest(m.skills[0].attention_out.parameters()))
        self.assertEqual(native_before,m.base_hash)
        self.assertEqual(stats['old_skill_example_rehearsal'],0)

    def test_causality_prevents_future_answer_bytes_leaking_into_previous_logits(self):
        m=self.make(8);m.add_skill('first')
        train_current(m,'first',self.train,self.val,steps=8,batch_size=4,eval_every=4)
        a=m(torch.tensor([[65,66,67]],dtype=torch.long),'first')
        b=m(torch.tensor([[65,66,67,88,77]],dtype=torch.long),'first')
        self.assertTrue(torch.allclose(a,b[:,:3],atol=1e-5,rtol=1e-5))

    def test_second_skill_does_not_change_old_predictions_or_old_weights(self):
        m=self.make(8);m.add_skill('first')
        train_current(m,'first',self.train,self.val,steps=8,batch_size=4,eval_every=4)
        old_logits=m(self.probe,'first').detach().clone()
        old_digest=parameter_digest(m.skills[0].parameters());native_digest=m.base_hash
        m.add_skill('second')
        train_current(m,'second',self.train,self.val,steps=8,batch_size=4,eval_every=4)
        self.assertEqual(m.base_hash,native_digest)
        self.assertEqual(parameter_digest(m.skills[0].parameters()),old_digest)
        self.assertTrue(torch.equal(m(self.probe,'first'),old_logits))

    def test_v3_export_restore_is_bit_exact(self):
        m=self.make(8);m.add_skill('first')
        train_current(m,'first',self.train,self.val,steps=5,batch_size=4,eval_every=5)
        before=m(self.probe,'first').detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'checkpoint.pt'
            m.export(p,meta={'qualified':True})
            restored=ContinualMentra.restore(p)
            self.assertEqual(restored.attention_rank,8)
            self.assertTrue(torch.equal(before,restored(self.probe,'first')))
            self.assertEqual(restored.base_hash,m.base_hash)

    def test_manifest_resume_inherits_attention_rank_and_rejects_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=self.make(8);m.add_skill('first');m.seal_skill('first')
            initial=root/'initial.pt';m.export(initial,meta={'qualified':True})
            for split in ('train','val','test'):
                (root/(split+'.jsonl')).write_text(json.dumps({'prompt':f'{split} prompt: ','answer':'Ada'})+'\n')
            manifest=root/'manifest.json';manifest.write_text(json.dumps({'skills':[
                {'name':'second','train':'train.jsonl','val':'val.jsonl','test':'test.jsonl'}]}))
            with self.assertRaisesRegex(ValueError,'ARCHITECTURE_MISMATCH_RESUME'):
                run_manifest(manifest,None,root/'bad.pt',root/'bad.json',rank=4,
                             attention_rank=0,resume=initial,steps=1,batch_size=2,
                             allow_unqualified=True)
            stats=run_manifest(manifest,None,root/'next.pt',root/'next.json',
                              rank=4,resume=initial,steps=1,batch_size=2,
                              allow_unqualified=True)
            self.assertEqual(stats['attention_rank'],8)
            restored=ContinualMentra.restore(root/'next.pt')
            self.assertEqual(restored.attention_rank,8)
            self.assertEqual(restored.names,['first','second'])

    def test_attention_has_exact_parameter_matched_plain_control(self):
        cfg=ModelConfig(context_size=88,n_layers=2,n_heads=4,d_model=48)
        plain=ContinualMentra(MentraLM(cfg),rank=24,readout_rank=32,attention_rank=0)
        causal=ContinualMentra(MentraLM(cfg),rank=8,readout_rank=32,attention_rank=8)
        plain.add_skill('actor');causal.add_skill('actor')
        self.assertEqual(sum(p.numel() for p in plain.current_parameters('actor')),14336)
        self.assertEqual(sum(p.numel() for p in causal.current_parameters('actor')),14336)

    def test_invalid_attention_ranks_rejected(self):
        for invalid in (-1,True,'8',33):
            with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,'INVALID_CAUSAL_ATTENTION_RANK'):
                self.make(invalid)


if __name__=='__main__':unittest.main()
