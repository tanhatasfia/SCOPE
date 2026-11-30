
import torch
from scope.core import CTLinear
from scope.kernels import _linear
for m in [1,5]:
    torch.manual_seed(12+m)
    layer=torch.nn.Linear(256,19)
    ct=CTLinear.from_linear(layer)
    x=torch.randn(m,256)
    x[0,:128]=0
    y=torch.empty(m,19)
    _linear[((m+3)//4,5)](x,ct.packed,ct.scales,ct.bias,y,
                          256,19,88,4,4,m,1)
    torch.testing.assert_close(y,ct(x),rtol=1e-5,atol=1e-5)
    print(f'PASS: CPU Triton interpreter agrees with reference M={m}, K=256, O=19')
