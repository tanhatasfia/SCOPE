import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None
from scope import oracle

@unittest.skipIf(torch is None, 'PyTorch not installed')
class TorchTests(unittest.TestCase):
    def test_reference_matches_independent_oracle(self):
        from scope.core import CTLinear, unpack11
        torch.manual_seed(2)
        layer = torch.nn.Linear(256,19)
        x=torch.randn(2,3,256)
        ct=CTLinear.from_linear(layer)
        n,s=oracle.encode(layer.weight.detach().numpy())
        expected=oracle.linear(x.numpy(),oracle.pack11(n),s,layer.bias.detach().numpy())
        np.testing.assert_allclose(ct(x).numpy(),expected,rtol=2e-6,atol=2e-6)
        np.testing.assert_array_equal(unpack11(ct.packed,256).numpy(),n)

    def test_calibration_folds_mean_residual(self):
        from scope.core import CTLinear
        torch.manual_seed(3)
        layer=torch.nn.Linear(128,7)
        x=torch.randn(16,128)
        ct=CTLinear.from_linear(layer)
        with torch.no_grad():
            corr=(layer(x)-ct(x)).mean(0)
            corrected=CTLinear.from_linear(layer,corr)
            torch.testing.assert_close((layer(x)-corrected(x)).mean(0),
                                       torch.zeros(7),rtol=0,atol=2e-7)

    def test_fused_group_unequal_widths_and_cache(self):
        from scope.core import CTLinear
        from scope.model import FusedGroup, Outlet
        layers=[CTLinear.from_linear(torch.nn.Linear(128,o)) for o in [7,5,3]]
        group=FusedGroup(layers)
        outlets=[Outlet(group,i) for i in range(3)]
        for _ in range(2):
            x=torch.randn(2,128)
            for i,l in enumerate(layers):
                torch.testing.assert_close(outlets[i](x),l(x))
            self.assertIsNone(group._input)
            self.assertIsNone(group._outputs)

    def test_zeros_and_packing_all_values(self):
        from scope.core import pack11, unpack11, CTLinear
        n=(torch.arange(128*9).reshape(9,128)%1025).int()
        torch.testing.assert_close(unpack11(pack11(n),128),n)
        layer=torch.nn.Linear(256,4)
        ct=CTLinear.from_linear(layer)
        torch.testing.assert_close(ct(torch.zeros(3,256)),layer.bias.expand(3,-1))

    def test_tiny_llama_calibration_and_replacement(self):
        try:
            from transformers import LlamaConfig,LlamaForCausalLM
        except ImportError:
            self.skipTest('transformers not installed')
        from scope.model import replace, projections
        from scope.experiment import calibrate,perplexity
        torch.manual_seed(9)
        config=LlamaConfig(vocab_size=32,hidden_size=128,intermediate_size=256,
                           num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2)
        model=LlamaForCausalLM(config).eval()
        windows=[torch.randint(0,32,(1,16))]
        corr, stats=calibrate(model,windows,positions=4)
        self.assertEqual(len(corr),7)
        self.assertTrue(all(s['tokens']==4 for s in stats.values()))
        replace(model,corr,backend='torch',fuse=True)
        result=perplexity(model,windows)
        self.assertTrue(np.isfinite(result['perplexity']))
        self.assertEqual(result['predicted_tokens'],15)

@unittest.skipIf(torch is None or not torch.cuda.is_available(), 'CUDA required')
class CUDATests(unittest.TestCase):
    def test_triton_matches_reference(self):
        from scope.core import CTLinear
        for k,o in [(128,11),(256,19),(384,8)]:
            for m in [1,5]:
                layer=torch.nn.Linear(k,o,device='cuda',dtype=torch.float16)
                x=torch.randn(m,k,device='cuda',dtype=torch.float16)
                x[0,:128]=0
                ct=CTLinear.from_linear(layer)
                ref=ct(x)
                ct.backend='triton'
                for stages in [1,4]:
                    ct.stages=stages
                    torch.testing.assert_close(ct(x),ref,rtol=2e-3,atol=2e-3)

if __name__=='__main__': unittest.main()
