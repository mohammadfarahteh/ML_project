import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
import core as C
import fast_tts as B
import models
import state as S
import training as T
import metrics as M


class ModelTests(unittest.TestCase):
    def test_decoder_activation_checkpoint_preserves_loss_and_gradients(self):
        S.seed(12);model=C.Reconstructor(16).train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.Dropout):layer.p=0
        checked=copy.deepcopy(model);checked.decoder_checkpoint_frames=4
        item=(F.one_hot(torch.tensor([1,2,3,4,1]),42).float(),
              F.normalize(torch.randn(256),dim=0),torch.randn(11,80))
        original=B.loss(model,[item]);original.backward()
        actual=B.loss(checked,[item]);actual.backward()
        torch.testing.assert_close(actual,original,atol=1e-6,rtol=1e-5)
        for (name,a),(other,b) in zip(model.named_parameters(),checked.named_parameters()):
            self.assertEqual(name,other)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=3e-5)

    def test_reference_waveform_augmentation_is_finite_and_repeatable(self):
        from reference_augmentation import TimeDomainSpecAugment
        augmentation=TimeDomainSpecAugment()
        waveform=torch.randn(2,5000);lengths=torch.tensor([1.,.8])
        S.seed(10);first=augmentation(waveform,lengths)
        S.seed(10);second=augmentation(waveform,lengths)
        torch.testing.assert_close(first,second,atol=0,rtol=0)
        self.assertTrue(torch.isfinite(first).all())
        self.assertIn(first.shape[1],[4750,5000,5250])

    def test_batched_detector_matches_unpadded_evaluation(self):
        S.seed(4)
        for profile in ['table','prose']:
            model=models.Detector(16,profile).eval()
            audio=[torch.randn(7,768),torch.randn(12,768)]
            texts=[C.encode_text('a'),C.encode_text('the car is blue')]
            with torch.no_grad():
                batch=models.detector_batch(model,audio,texts)
                for x,t,actual in zip(audio,texts,batch):
                    torch.testing.assert_close(actual,model(x,t),atol=3e-6,rtol=3e-5)

    def test_table_profile_preserves_existing_table_architecture(self):
        S.seed(5);old=C.Detector(768,16).eval()
        new=models.Detector(16,'table').eval();new.load_state_dict(old.state_dict())
        audio=torch.randn(8,768);text=C.encode_text('example')
        with torch.no_grad():torch.testing.assert_close(old(audio,text),new(audio,text))

    def test_batched_training_and_frozen_tts_gradient(self):
        S.seed(8);model=models.Detector(16,'prose').train()
        tts=B.freeze_for_input_gradients(C.Reconstructor(16))
        inputs=[torch.randn(7,768),torch.randn(10,768)]
        logits=models.detector_batch(model,inputs,[C.encode_text('one'),C.encode_text('two')])
        loss=sum(B.loss(tts,[(C.extract_phoneme_sequence(x),F.normalize(torch.randn(256),dim=0),torch.randn(6,80))]) for x in logits)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None),0)
        self.assertTrue(all(p.grad is None for p in tts.parameters()))

    def test_acoustic_freezes_only_frontend_and_has_reference_head(self):
        from transformers import Wav2Vec2Config
        cfg=Wav2Vec2Config(hidden_size=768,num_hidden_layers=1,num_attention_heads=12,
            intermediate_size=32,conv_dim=(8,8),conv_kernel=(10,3),conv_stride=(5,2),
            num_conv_pos_embeddings=16,apply_spec_augment=False)
        model=models.Acoustic(config=cfg.to_dict())
        self.assertTrue(all(not p.requires_grad for p in model.net.feature_extractor.parameters()))
        self.assertTrue(any(p.requires_grad for p in model.net.encoder.parameters()))
        self.assertEqual(model.head[0].out_features,384)
        self.assertEqual(model.head[-1].out_features,42)
        with torch.no_grad():self.assertEqual(model(torch.randn(2,600)).shape[-1],42)


class StateTests(unittest.TestCase):
    def test_partial_mdd_evaluation_is_explicit_and_labeled(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);system=folder/'ctc-only';system.mkdir()
            model=models.Detector(16,'table')
            config={'smoke':True};saved_config=dict(config,system='ctc-only')
            S.save(system/'best.pt',dict(config=saved_config,model=model.state_dict(),epoch=1))
            S.save(system/'last.pt',dict(config=saved_config,complete=False,epoch=1))
            args=SimpleNamespace(folder=folder,width=16,profile='table',smoke=True,
                device=torch.device('cpu'),condition='unseen',allow_partial_mdd=False)
            row=SimpleNamespace(speaker_id='test',prompt_id='one',sentence='one',canonical=['aa'],spoken=['aa'],
                                canonical_aligned=None,spoken_aligned=None)
            def features(row):return torch.randn(6,768),torch.zeros(256),torch.zeros(6,80)
            with self.assertRaisesRegex(ValueError,'unfinished'):T.evaluate_checkpoint(args,{'test':[row]},config,'ctc-only')
            args.allow_partial_mdd=True
            with patch.object(T,'load_features',return_value=(None,None,features)):
                T.evaluate_checkpoint(args,{'test':[row]},config,'ctc-only')
            metrics=json.loads((system/'test_metrics.json').read_text())
            self.assertFalse(metrics['mdd_training_complete'])
            self.assertEqual(metrics['completed_epochs'],1)

    def test_partial_tts_cannot_be_presented_as_a_full_schedule(self):
        with self.assertRaisesRegex(ValueError,'partial'):T.require_tts_schedule({'complete':False},False)
        T.require_tts_schedule({'complete':False},True)
        T.require_tts_schedule({'complete':True},False)

    def test_random_state_roundtrip_includes_numpy_specaugment(self):
        import numpy as np
        import random
        S.seed(19);value=S.rng()
        expected=(np.random.rand(5),random.random(),torch.rand(5))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'rng.pt';S.save(path,value)
            S.restore(torch.load(path,weights_only=True))
        np.testing.assert_array_equal(np.random.rand(5),expected[0])
        self.assertEqual(random.random(),expected[1])
        torch.testing.assert_close(torch.rand(5),expected[2],atol=0,rtol=0)

    def test_tts_checkpoint_resume_reproduces_uninterrupted_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            rows={'adaptation':[SimpleNamespace(spoken=['aa','b']),SimpleNamespace(spoken=['b','aa'])]}
            def features(row):return torch.zeros(3,768),F.normalize(torch.arange(256).float(),dim=0),torch.zeros(6,80)
            def args(name,budget):
                folder=Path(temporary)/name;folder.mkdir(exist_ok=True)
                return SimpleNamespace(folder=folder,width=16,device=torch.device('cpu'),
                    tts_steps=4,tts_batch=2,tts_microbatch=2,checkpoint_every=1,
                    max_updates=budget,completed_this_process=0)
            with patch.object(T,'load_features',return_value=(None,None,features)):
                a=args('full',0);T.tts(a,rows,{'test':True})
                b=args('resume',2)
                with self.assertRaises(T.Paused):T.tts(b,rows,{'test':True})
                self.assertEqual(torch.load(b.folder/'tts_last.pt',weights_only=True)['next'],2)
                b.max_updates=0;b.completed_this_process=0;T.tts(b,rows,{'test':True})
                full=torch.load(a.folder/'tts_last.pt',weights_only=True)
                resumed=torch.load(b.folder/'tts_last.pt',weights_only=True)
                self.assertTrue(resumed['complete'])
                for name,tensor in full['model'].items():torch.testing.assert_close(tensor,resumed['model'][name],atol=0,rtol=0)

    def test_configuration_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'last.pt';S.save(p,{'config':{'width':512}})
            with self.assertRaisesRegex(ValueError,'Incompatible'):S.load(p,{'width':256})

    def test_reference_inventory(self):
        values=[x.split()[0] for x in (Path(__file__).parent/'references/arpa_phonemes').read_text().splitlines() if x.strip()]
        self.assertEqual(C.PHONEME_SET[1:-1],values)
        self.assertEqual(len(C.PHONEME_SET),42)


class MetricTests(unittest.TestCase):
    def test_detection_counts_and_deletion_insertion_cases(self):
        cases=[(['aa','b'],['aa','p'],['aa','b'],{'TA':1,'FA':1}),
               (['aa','b'],['aa','p'],['aa','p'],{'TA':1,'TR':1,'CD':1}),
               (['aa','b'],['aa'],['aa'],{'TA':1,'TR':1,'CD':1}),
               (['aa'],['aa','b'],['aa','p'],{'TA':1,'TR':1,'DE':1})]
        for canonical,spoken,predicted,expected in cases:
            actual=M.counts(canonical,spoken,predicted)
            for key,value in expected.items():self.assertEqual(actual[key],value)
            self.assertEqual(actual['TR'],actual['CD']+actual['DE'])

    def test_no_invented_undefined_scores(self):
        scores=M.scores({})
        self.assertIsNone(scores['accuracy']);self.assertIsNone(scores['F1'])


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
