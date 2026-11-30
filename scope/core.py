import torch
from torch import nn
from .oracle import N, G

@torch.no_grad()
def encode(v):
    if v.shape[-1] % G:
        raise ValueError('input dimension must be divisible by 128')
    z = v.float().reshape(*v.shape[:-1], -1, G)
    s = z.abs().amax(-1)
    n = torch.round((N/2)*(1 + z / s.masked_fill(s == 0, 1).unsqueeze(-1)))
    return n.clamp_(0, N).to(torch.int32).reshape(v.shape), s

@torch.no_grad()
def pack11(n):
    if n.ndim != 2 or n.shape[-1] % G:
        raise ValueError('expected [outputs, inputs divisible by 128]')
    if n.is_floating_point() or bool(((n < 0) | (n > N)).any()):
        raise ValueError('integer counts must lie in [0,1024]')
    rows, k = n.shape
    # 32 counts occupy exactly 11 words. Disjoint fields, accumulated in int64.
    v = n.to(torch.int64).reshape(rows, -1, 32)
    packed = torch.zeros((*v.shape[:-1], 11), device=n.device, dtype=torch.int64)
    for i in range(32):
        word, shift = divmod(11*i, 32)
        packed[..., word] |= (v[..., i] << shift) & 0xffffffff
        if shift > 21:
            packed[..., word+1] |= v[..., i] >> (32-shift)
    # int32 stores uint32 bit patterns; bit extraction first widens and masks.
    return packed.reshape(rows, -1).to(torch.int32).contiguous()

@torch.no_grad()
def unpack11(packed, k):
    i = torch.arange(k, device=packed.device)
    word, shift = (11*i)//32, (11*i)%32
    p = packed.to(torch.int64) & 0xffffffff
    lo = p[:, word] >> shift
    hi = p[:, (word+1).clamp_max(p.shape[1]-1)] << (32-shift)
    return ((lo | torch.where(shift > 21, hi, 0)) & 2047).to(torch.int32)

def product(nw, nx):
    a = (torch.clamp(nw + nx - N, min=0) + torch.minimum(nw, nx)) // 2
    d = N - nw - nx + a
    return 2*(a+d).float()/N - 1

@torch.no_grad()
def reference_linear(x, packed, scales, bias, output_chunk=16, token_chunk=8):
    k = x.shape[-1]
    flat = x.reshape(-1, k)
    nw = unpack11(packed, k)
    y = torch.empty((len(flat), len(nw)), device=x.device, dtype=torch.float32)
    for t in range(0, len(flat), token_chunk):
        nx, sx = encode(flat[t:t+token_chunk])
        for o in range(0, len(nw), output_chunk):
            acc = torch.zeros((len(nx), min(output_chunk, len(nw)-o)), device=x.device)
            for g in range(k//G):
                sl = slice(g*G, (g+1)*G)
                p = product(nw[None, o:o+output_chunk, sl], nx[:, None, sl]).sum(-1)
                acc += p * sx[:, g, None] * scales[None, o:o+output_chunk, g]
            y[t:t+len(nx), o:o+output_chunk] = acc + bias[None, o:o+output_chunk]
    return y.reshape(*x.shape[:-1], len(nw)).to(x.dtype)

class CTLinear(nn.Module):
    def __init__(self, packed, scales, bias, in_features, backend='torch', stages=1):
        super().__init__()
        self.register_buffer('packed', packed)
        self.register_buffer('scales', scales.float())
        self.register_buffer('bias', bias.float())
        self.in_features, self.out_features = in_features, len(scales)
        self.backend, self.stages = backend, stages

    @classmethod
    @torch.no_grad()
    def from_linear(cls, layer, correction=None, backend='torch', stages=1):
        n, s = encode(layer.weight)
        b = torch.zeros(layer.out_features, device=layer.weight.device, dtype=torch.float32)
        if layer.bias is not None:
            b += layer.bias.float()
        if correction is not None:
            if correction.shape != b.shape:
                raise ValueError('wrong correction shape')
            b += correction.to(b.device, torch.float32)
        return cls(pack11(n), s, b, layer.in_features, backend, stages)

    @torch.no_grad()
    def forward(self, x):
        if x.shape[-1] != self.in_features or x.device != self.packed.device:
            raise ValueError('input shape/device does not match CT weights')
        if self.backend == 'triton':
            from .kernels import linear
            return linear(x, self.packed, self.scales, self.bias, self.stages)
        return reference_linear(x, self.packed, self.scales, self.bias)
