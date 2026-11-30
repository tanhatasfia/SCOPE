import weakref
import torch
from torch import nn
from .core import CTLinear

PROJECTIONS = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')

def projections(model):
    for bi, block in enumerate(model.model.layers):
        for parent_name in ('self_attn', 'mlp'):
            parent = getattr(block, parent_name)
            for name in PROJECTIONS:
                if hasattr(parent, name):
                    layer = getattr(parent, name)
                    yield f'model.layers.{bi}.{parent_name}.{name}', parent, name, layer

class FusedGroup(nn.Module):
 
    def __init__(self, layers):
        super().__init__()
        self.sizes = [l.out_features for l in layers]
        self.linear = CTLinear(torch.cat([l.packed for l in layers]),
                               torch.cat([l.scales for l in layers]),
                               torch.cat([l.bias for l in layers]),
                               layers[0].in_features, layers[0].backend, layers[0].stages)
        self.clear()

    def clear(self):
        self._input, self._outputs, self._seen = None, None, set()

    def output(self, index, x):
        if x is not self._input or index in self._seen:
            self._input = x
            self._outputs = self.linear(x).split(self.sizes, dim=-1)
            self._seen = set()
        out = self._outputs[index]
        self._seen.add(index)
        if len(self._seen) == len(self.sizes):
            self.clear()
        return out

class Outlet(nn.Module):
    def __init__(self, group, index):
        super().__init__()
        self._group = weakref.ref(group)
        self.index = index
        self.in_features = group.linear.in_features
        self.out_features = group.sizes[index]
    def forward(self, x):
        return self._group().output(self.index, x)

@torch.no_grad()
def replace(model, corrections=None, backend='torch', stages=1, fuse=False):
    for key, parent, name, layer in list(projections(model)):
        if not isinstance(layer, nn.Linear):
            raise ValueError(f'{key} is already replaced or unsupported')
        corr = None if corrections is None else corrections[key]
        setattr(parent, name, CTLinear.from_linear(layer, corr, backend, stages))
    if fuse:
        for block in model.model.layers:
            for parent, names, label in (
                (block.self_attn, ('q_proj','k_proj','v_proj'), '_scope_qkv'),
                (block.mlp, ('gate_proj','up_proj'), '_scope_gate_up')):
                group = FusedGroup([getattr(parent, n) for n in names])
                setattr(parent, label, group)
                for i, name in enumerate(names):
                    setattr(parent, name, Outlet(group, i))
    model.eval()
    return model
