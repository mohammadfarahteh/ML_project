import unittest
import torch
from torch.nn import functional as F
import core as C
import fast_tts as B


class BatchTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(4)

    def sample(self,p,t,device='cpu'):
        phone=F.one_hot(torch.randint(1,len(C.PHONEME_SET),(p,),device=device),len(C.PHONEME_SET)).float()
        return phone,F.normalize(torch.randn(256,device=device),dim=0),torch.randn(t,80,device=device)

    def test_single_sequence_matches_existing_model(self):
        model=C.Reconstructor(16).eval()
        for p in [1,7]:
            item=self.sample(p,9)
            reference=model(item[0],item[1],9,item[2])
            batch=B.collate([item])
            actual=B.forward_batch(model,*batch)
            for x,y in zip(reference,actual):torch.testing.assert_close(x,y[0],atol=2e-6,rtol=2e-5)

    def test_padding_does_not_change_eval_predictions(self):
        model=C.Reconstructor(16).eval()
        items=[self.sample(1,6),self.sample(9,11)]
        actual=B.forward_batch(model,*B.collate(items))
        for i,item in enumerate(items):
            reference=model(item[0],item[1],len(item[2]),item[2])
            for x,y in zip(reference,actual):torch.testing.assert_close(x,y[i,:len(x)],atol=3e-6,rtol=3e-5)

    def test_training_loss_and_gradients_are_finite(self):
        model=C.Reconstructor(16).train()
        loss=B.loss(model,[self.sample(3,6),self.sample(7,9)])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for parameter in model.parameters():
            if parameter.grad is not None:self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_frozen_rnn_input_gradients_on_cuda(self):
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        model=B.freeze_for_input_gradients(C.Reconstructor(16).cuda())
        item=self.sample(7,9,'cuda');phone=item[0].requires_grad_()
        self.assertFalse(model.training)
        loss=B.loss(model,[(phone,item[1],item[2])]);loss.backward()
        self.assertGreater(phone.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(not m.training for m in model.modules() if isinstance(m,torch.nn.Dropout)))


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
