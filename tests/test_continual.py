"""Core neural-weight integrity and replay-free skill acquisition tests."""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
import torch
from mentra.model import MentraLM,ModelConfig
from mentra.continual import (ContinualMentra,Example,read_jsonl,validate_splits,
                              prepare,train_current,run_manifest,parameter_digest)


class ContinualRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        self.cfg=ModelConfig(vocab_size=256,context_size=64,n_layers=2,n_heads=4,d_model=32)
        self.model=ContinualMentra(MentraLM(self.cfg),rank=4,reuse=True)
        self.a=(Example('A context one?\nAnswer: ','Y'),
                Example('A context two?\nAnswer: ','Y'),
                Example('A context three?\nAnswer: ','Y'),
                Example('A context four?\nAnswer: ','Y'))
        self.b=(Example('B unseen one?\nAnswer: ','Y'),
                Example('B unseen two?\nAnswer: ','Y'))
        self.c=(Example('C unseen one?\nAnswer: ','Y'),)

    def test_frozen_source_and_actual_new_neural_updates(self):
        base_hash=self.model.base_hash
        self.model.add_skill('first')
        previous=parameter_digest(self.model.skills[0].parameters())
        records=train_current(self.model,'first',self.a,self.b,steps=60,batch_size=4,eval_every=10)
        self.assertEqual(base_hash,self.model.base_hash)
        self.assertNotEqual(previous,parameter_digest(self.model.skills[0].parameters()))
        self.assertEqual(records['old_skill_example_rehearsal'],0)
        self.assertLessEqual(records['optimizer_steps'],60)
        self.assertEqual(records['new_skill_example_presentations'],4*records['optimizer_steps'])
        self.assertTrue(all(not p.requires_grad for p in self.model.native.parameters()))
        self.assertTrue(all(not p.requires_grad for p in self.model.skills[0].parameters()))

    def test_prior_skill_predictions_bit_identical_after_next_skill_update(self):
        self.model.add_skill('alpha')
        train_current(self.model,'alpha',self.a,self.b,steps=25,batch_size=4)
        tokens=torch.tensor([list('A sample'.encode())],dtype=torch.long)
        self.model.eval()
        prior_logits=self.model(tokens,'alpha').detach().clone()
        native_logits=self.model(tokens,'base').detach().clone()
        prior_hash=parameter_digest(self.model.skills[0].parameters())
        self.model.add_skill('beta')
        train_current(self.model,'beta',self.a,self.b,steps=25,batch_size=4)
        self.assertTrue(torch.equal(prior_logits,self.model(tokens,'alpha')))
        self.assertTrue(torch.equal(native_logits,self.model(tokens,'base')))
        self.assertEqual(prior_hash,parameter_digest(self.model.skills[0].parameters()))
        self.assertEqual(self.model.skills[1].gates.numel(),1)

    def test_roundtrip_checkpoint_preserves_all_outputs_and_skill_names(self):
        self.model.add_skill('first')
        train_current(self.model,'first',self.a,self.b,steps=10,batch_size=2)
        self.model.add_skill('second')
        train_current(self.model,'second',self.a,self.b,steps=10,batch_size=2)
        tokens=torch.tensor([list('A sample'.encode())],dtype=torch.long)
        self.model.eval()
        original={skill:self.model(tokens,skill).detach().clone() for skill in ('base','first','second')}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'learner.pt';self.model.export(path)
            read=ContinualMentra.restore(path)
            self.assertEqual(read.names,['first','second'])
            self.assertEqual(read.base_hash,self.model.base_hash)
            for skill in original:
                self.assertTrue(torch.equal(original[skill],read(tokens,skill)),skill)

    def test_prepare_masks_all_prompt_labels_and_includes_completion(self):
        ex=(Example('Q: ','ok'),)
        x,y=prepare(ex,64)[0]
        self.assertEqual(x.tolist(),list(b'Q: ok\n')[:-1])
        self.assertEqual(y.tolist(),[-100,-100,ord('o'),ord('k'),10])

    def test_strict_split_leakage_and_context_guard(self):
        with self.assertRaisesRegex(ValueError,'PROMPT_LEAKAGE'):
            validate_splits(self.a,self.a,self.c,64)
        with self.assertRaisesRegex(ValueError,'NATIVE_CONTEXT'):
            validate_splits((Example('x'*64,'yes'),),self.b,self.c,64)
        self.assertIsNone(validate_splits(self.a,self.b,self.c,64))

    def test_names_order_and_unknown_skill_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'INVALID_SKILL_NAME'):self.model.add_skill('../unsafe')
        self.model.add_skill('a')
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):self.model.add_skill('a')
        with self.assertRaisesRegex(ValueError,'UNKNOWN_SKILL'):
            self.model(torch.zeros((1,2),dtype=torch.long),'inexistent')
        with self.assertRaisesRegex(ValueError,'ONLY_CURRENT'):
            self.model.current_parameters('base')
        with self.assertRaisesRegex(ValueError,'BAD_PROMPT'):
            self.model.complete('',skill='a')

    def test_resume_learns_second_skill_without_first_skill_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            torch.save({'config':asdict(self.cfg),'model':self.model.native.state_dict(),
                        'tokenizer':'utf8-bytes-v1','steps':20},folder/'original.pt')
            for split,rows in [('train',self.a),('val',self.b),('test',self.c)]:
                (folder/(split+'.jsonl')).write_text(''.join(json.dumps({'prompt':r.prompt,'answer':r.answer})+'\n' for r in rows))
            (folder/'manifest_a.json').write_text(json.dumps({'skills':[
                {'name':'one','train':'train.jsonl','val':'val.jsonl','test':'test.jsonl'}]}))
            first=run_manifest(folder/'manifest_a.json',folder/'original.pt',
                folder/'stage1.pt',folder/'stage1.json',steps=150,batch_size=4,rank=4)
            self.assertEqual(first['status'],'development_qualified_not_verified_transfer')
            old=ContinualMentra.restore(folder/'stage1.pt')
            probe=torch.tensor([list(b'A sample')],dtype=torch.long)
            old_logits=old(probe,'one').detach().clone()
            old_hash=parameter_digest(old.skills[0].parameters())
            # Removing previous task files proves resumed training is not reading
            # its previous lesson examples, unlike replay-based strategies.
            for split in ('train','val','test'):(folder/(split+'.jsonl')).unlink()
            for split,rows in [('newtrain',self.a),('newval',self.b),('newtest',self.c)]:
                (folder/(split+'.jsonl')).write_text(''.join(json.dumps({'prompt':r.prompt+' second','answer':r.answer})+'\n' for r in rows))
            (folder/'manifest_b.json').write_text(json.dumps({'skills':[
                {'name':'two','train':'newtrain.jsonl','val':'newval.jsonl','test':'newtest.jsonl'}]}))
            second=run_manifest(folder/'manifest_b.json',None,
                folder/'stage2.pt',folder/'stage2.json',resume=folder/'stage1.pt',
                steps=150,batch_size=4,rank=4,allow_unqualified=True)
            self.assertEqual(second['previous_skills'],['one'])
            self.assertEqual(second['old_training_data_replayed'],0)
            reloaded=ContinualMentra.restore(folder/'stage2.pt')
            self.assertTrue(torch.equal(old_logits,reloaded(probe,'one')))
            self.assertEqual(old_hash,parameter_digest(reloaded.skills[0].parameters()))
            self.assertEqual(reloaded.names,['one','two'])
            self.assertFalse((folder/'train.jsonl').exists())

    def test_unqualified_skill_is_refused_without_model_export(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            torch.save({'config':asdict(self.cfg),'model':self.model.native.state_dict(),
                        'tokenizer':'utf8-bytes-v1','steps':20},folder/'original.pt')
            for split,rows in [('train',self.a),('val',self.b),('test',self.c)]:
                (folder/(split+'.jsonl')).write_text(''.join(json.dumps({'prompt':r.prompt,'answer':r.answer})+'\n' for r in rows))
            (folder/'manifest.json').write_text(json.dumps({'skills':[
                {'name':'unmastered','train':'train.jsonl','val':'val.jsonl','test':'test.jsonl'}]}))
            with self.assertRaisesRegex(RuntimeError,'SKILL_NOT_QUALIFIED'):
                run_manifest(folder/'manifest.json',folder/'original.pt',folder/'fail.pt',
                             folder/'fail.json',steps=1,batch_size=2,rank=4)
            self.assertFalse((folder/'fail.pt').exists())
            self.assertEqual(json.loads((folder/'fail.json').read_text())['status'],
                             'REFUSED_UNQUALIFIED_NEURAL_SKILL')

    def test_jsonl_rejects_malformed_duplicate_and_blank_answers(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rows.jsonl'
            p.write_text('{"prompt":"Hi","answer":"ok"}\n{"prompt":"Hi","answer":"yes"}\n')
            with self.assertRaisesRegex(ValueError,'DUPLICATE_PROMPTS'):read_jsonl(p)
            p.write_text('{"prompt":"Hi","answer":""}\n')
            with self.assertRaisesRegex(ValueError,'INVALID_EXAMPLE'):read_jsonl(p)
            p.write_text('invalid\n')
            with self.assertRaisesRegex(ValueError,'MALFORMED_JSONL'):read_jsonl(p)

    def test_end_to_end_training_manifest_creates_neural_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            base=MentraLM(self.cfg)
            path=folder/'original.pt'
            torch.save({'config':asdict(self.cfg),'model':base.state_dict(),
                        'tokenizer':'utf8-bytes-v1','steps':20},path)
            for split,rows in [('train',self.a),('val',self.b),('test',self.c)]:
                (folder/(split+'.jsonl')).write_text(''.join(json.dumps({'prompt':r.prompt,'answer':r.answer})+'\n' for r in rows))
            spec={'skills':[{'name':'extract','train':'train.jsonl','val':'val.jsonl','test':'test.jsonl'}]}
            (folder/'manifest.json').write_text(json.dumps(spec))
            out=run_manifest(folder/'manifest.json',path,folder/'learner.pt',folder/'report.json',
                             steps=3,batch_size=2,rank=4,allow_unqualified=True)
            self.assertEqual(out['old_training_data_replayed'],0)
            self.assertTrue((folder/'learner.pt').exists())
            self.assertTrue((folder/'report.json').exists())
            loaded=ContinualMentra.restore(folder/'learner.pt')
            self.assertEqual(loaded.names,['extract'])
            self.assertIn('final_test_free_generation',out['skills'][0])

if __name__=='__main__':unittest.main()
