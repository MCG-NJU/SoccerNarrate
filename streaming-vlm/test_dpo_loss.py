import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from train_dpo import DPOArguments, _forward_logps, preference_loss


class LossTests(unittest.TestCase):
    def test_sum_dpo_and_half_weight_mean_nll_at_equal_reference(self):
        chosen = torch.tensor([-88.], requires_grad=True)
        rejected = torch.tensor([-146.], requires_grad=True)
        loss, margin, _ = preference_loss(chosen,rejected,chosen.detach(),rejected.detach(),
                                          torch.tensor([61]),torch.tensor([73]),
                                          beta=.1,length_norm=False,nll_weight=.5)
        self.assertEqual(margin.item(), 0.)
        cgrad, rgrad = torch.autograd.grad(loss,(chosen,rejected))
        torch.testing.assert_close(cgrad, torch.tensor([-.05-.5/61]))
        torch.testing.assert_close(rgrad, torch.tensor([.05]))

    def test_reference_formula_and_token_normalized_anchor_grad(self):
        for normalized in (False, True):
            c = torch.tensor([-12.,-1.],requires_grad=True)
            r = torch.tensor([-7.,-4.],requires_grad=True)
            cn, rn = torch.tensor([4,1]), torch.tensor([2,4])
            rc, rr = torch.tensor([-10.,-2.]), torch.tensor([-9.,-3.])
            loss, m, stats = preference_loss(c,r,rc,rr,cn,rn,beta=.1,length_norm=normalized,nll_weight=.05)
            margin = .1*((c-rc)/(cn if normalized else 1) - (r-rr)/(rn if normalized else 1))
            oracle = -F.logsigmoid(margin).mean() - .05*(c/cn).mean()
            torch.testing.assert_close(m,margin)
            torch.testing.assert_close(loss,oracle)
            self.assertEqual(stats["nll_loss"].item(),2.)
            self.assertEqual(stats["rejected_logp_mean"].item(),-2.25)
            for a,b in zip(torch.autograd.grad(loss,(c,r)),torch.autograd.grad(oracle,(c,r))):
                torch.testing.assert_close(a,b)
        self.assertEqual(DPOArguments().nll_weight, .5)
        self.assertFalse(DPOArguments().length_norm)

    def test_only_project_causal_predecessors_with_batched_padding(self):
        torch.manual_seed(42)
        scores = torch.randn(2,7,17,requires_grad=True)
        labels = torch.tensor([[-100,-100,5,6,-100,-100,7],[-100,-100,-100,8,2,-100,-100]])
        class Model:
            def __call__(self, *, use_cache, logits_to_keep):
                self.indices = logits_to_keep.tolist()
                return SimpleNamespace(logits=scores.index_select(1,logits_to_keep))
        model = Model()
        sums, lengths = _forward_logps(model,{},labels)
        self.assertEqual(model.indices,[1,2,3,5])
        self.assertEqual(lengths.tolist(),[3,2])
        ref = -F.cross_entropy(scores[:,:-1].transpose(1,2),labels[:,1:],reduction="none").sum(1)
        torch.testing.assert_close(sums,ref)
        torch.testing.assert_close(torch.autograd.grad(sums.sum(),scores)[0],torch.autograd.grad(ref.sum(),scores)[0])
        with self.assertRaisesRegex(ValueError,"supervised"):
            _forward_logps(model,{},labels.fill_(-100))

    def test_legacy_forward_selects_before_projecting(self):
        class LegacyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(4, 6)

            def get_output_embeddings(self):
                return self.head

            def forward(self, *, features, use_cache):
                return SimpleNamespace(logits=self.head(features))

        model = LegacyModel()
        features = torch.randn(1, 5, 4)
        labels = torch.tensor([[-100, 2, -100, 1, -100]])
        projected = []
        with model.head.register_forward_hook(lambda _, args, out: projected.append(args[0].shape[1])):
            sums, _ = _forward_logps(model, {"features": features}, labels)
            full = model(features=features, use_cache=False).logits
        self.assertEqual(projected, [2, 5])
        target = -F.cross_entropy(full[:, :-1].transpose(1, 2), labels[:, 1:], reduction="sum")
        torch.testing.assert_close(sums[0], target)
