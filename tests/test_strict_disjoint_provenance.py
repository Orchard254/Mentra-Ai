"""Fail closed across training sessions even when question suffixes differ."""
from __future__ import annotations
import hashlib,json,tempfile,unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import torch
from mentra.model import MentraLM,ModelConfig
from mentra.continual import ContinualMentra,source_fingerprints,checked_prior_fingerprints,run_manifest

class StrictDisjoint(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        torch.manual_seed(922)
        cfg=ModelConfig(context_size=64,n_layers=1,n_heads=4,d_model=32)
        self.base=self.root/'base.pt'
        m=MentraLM(cfg)
        torch.save({'config':asdict(cfg),'model':m.state_dict(),'tokenizer':'utf8-bytes-v1'},self.base)
        self.cfg=cfg
    def files(self,sets,name='old'):
        names={}
        for split,entries in sets.items():
            p=self.root/(split+'.jsonl')
            p.write_text(''.join(json.dumps({'prompt':prompt,'answer':'Ada','source_text':raw})+'\n'
                                 for raw,prompt in entries))
            names[split]=p.name
        manifest=self.root/'manifest.json'
        manifest.write_text(json.dumps({'skills':[{'name':name,'train':names['train'],
                                                     'val':names['val'],'test':names['test']}]}))
        return manifest

    def test_same_raw_sentence_with_different_question_rejected(self):
        m=self.files({'train':[('Asha helps Omar.','Asha helps Omar. Who acts? ')],
                      'val':[('Asha helps Omar.','Asha helps Omar. Who receives? ')],
                      'test':[('Liam guides Mira.','Liam guides Mira. Who acts? ')]})
        with patch('mentra.continual.train_current',side_effect=AssertionError('OPTIMIZER_CALLED')):
            with self.assertRaisesRegex(ValueError,'SOURCE_TEXT_LEAKAGE'):
                run_manifest(m,self.base,self.root/'out.pt',self.root/'out.json',steps=1,
                             strict_disjoint=True,allow_unqualified=True)
        self.assertFalse((self.root/'out.pt').exists())

    def test_raw_text_must_match_actual_prompt(self):
        p=self.root/'bad.jsonl'
        for source in ('Other sentence.',None,'  Asha helps Omar.  '):
            payload={'prompt':'Asha helps Omar. Who acts? ','answer':'Ada'}
            if source is not None:payload['source_text']=source
            p.write_text(json.dumps(payload)+'\n')
            with self.subTest(source=source),self.assertRaisesRegex(ValueError,'MISSING_OR_INVALID_SOURCE_TEXT'):
                source_fingerprints(p)

    def test_strict_first_checkpoint_stores_hashed_provenance_not_raw_inputs(self):
        m=self.files({'train':[('Asha helps Omar.','Asha helps Omar. Who acts? ')],
                      'val':[('Liam guides Mira.','Liam guides Mira. Who acts? ')],
                      'test':[('Ruth calls Zane.','Ruth calls Zane. Who acts? ')]})
        result=run_manifest(m,self.base,self.root/'out.pt',self.root/'out.json',steps=1,
                            strict_disjoint=True,allow_unqualified=True)
        self.assertTrue(result['strict_disjoint_verified'])
        payload=torch.load(self.root/'out.pt',weights_only=True)
        meta=payload['meta'];self.assertTrue(meta['strict_source_provenance'])
        self.assertEqual(len(meta['source_fingerprints']),3)
        self.assertNotIn('Asha helps Omar.',str(meta))
        self.assertEqual(len(checked_prior_fingerprints(payload)),3)

    def prior(self,qualified=True,strict=True):
        m=ContinualMentra(MentraLM(self.cfg),rank=8,readout_rank=0)
        m.add_skill('old');m.seal_skill('old')
        src='Asha helps Omar.'
        finger=hashlib.sha256(b'mentra-source-text-v1\0'+src.encode()).hexdigest()
        ckpt=self.root/'prior.pt'
        meta={'qualified':qualified}
        if strict:meta.update({'strict_source_provenance':True,'source_fingerprints':[finger]})
        m.export(ckpt,meta=meta)
        return ckpt

    def test_resume_rejects_old_raw_source_with_new_query_suffix(self):
        initial=self.prior()
        manifest=self.files({'train':[('Asha helps Omar.','Asha helps Omar. Who receives? ')],
                             'val':[('Liam guides Mira.','Liam guides Mira. Who receives? ')],
                             'test':[('Ruth calls Zane.','Ruth calls Zane. Who receives? ')]},name='recipient')
        with patch('mentra.continual.train_current',side_effect=AssertionError('OPTIMIZER_CALLED')):
            with self.assertRaisesRegex(ValueError,'SOURCE_TEXT_REPLAY_ACROSS_SKILLS'):
                run_manifest(manifest,None,self.root/'out.pt',self.root/'out.json',
                             resume=initial,strict_disjoint=True,steps=1)
        self.assertFalse((self.root/'out.pt').exists())

    def test_resume_rejects_pre_provenance_legacy_checkpoint(self):
        ckpt=self.prior(strict=False)
        manifest=self.files({'train':[('Asha helps Omar.','Asha helps Omar. Who receives? ')],
                             'val':[('Liam guides Mira.','Liam guides Mira. Who receives? ')],
                             'test':[('Ruth calls Zane.','Ruth calls Zane. Who receives? ')]},name='recipient')
        with self.assertRaisesRegex(ValueError,'PREVIOUS_CHECKPOINT_LACKS_DISJOINT_PROVENANCE'):
            run_manifest(manifest,None,self.root/'out.pt',self.root/'out.json',
                         resume=ckpt,strict_disjoint=True,steps=1)

    def test_resume_new_sentences_accepted_without_old_files(self):
        ckpt=self.prior()
        manifest=self.files({'train':[('Dina thanks Cleo.','Dina thanks Cleo. Who receives? ')],
                             'val':[('Liam guides Mira.','Liam guides Mira. Who receives? ')],
                             'test':[('Ruth calls Zane.','Ruth calls Zane. Who receives? ')]},name='recipient')
        result=run_manifest(manifest,None,self.root/'out.pt',self.root/'out.json',
                            resume=ckpt,strict_disjoint=True,steps=1,allow_unqualified=True)
        self.assertEqual(result['old_training_data_replayed'],0)
        self.assertTrue(result['cross_skill_input_disjoint_verified'])
        payload=torch.load(self.root/'out.pt',weights_only=True)
        self.assertEqual(len(checked_prior_fingerprints(payload)),4)

    def test_forged_or_malformed_checkpoint_provenance_refused(self):
        for values in (["Asha helps Omar."],["z"*64],[],["a"*64,"a"*64]):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError,'PREVIOUS_CHECKPOINT_PROVENANCE_MALFORMED'):
                    checked_prior_fingerprints({'meta':{'strict_source_provenance':True,'source_fingerprints':values}})

if __name__=='__main__':unittest.main()
