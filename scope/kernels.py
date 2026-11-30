
import torch
import triton
import triton.language as tl

@triton.jit
def _linear(X, W, S, B, Y, K: tl.constexpr, O: tl.constexpr,
            WORDS: tl.constexpr, BM: tl.constexpr, BO: tl.constexpr,
            M: tl.constexpr, STAGES: tl.constexpr):
    m = tl.program_id(0)*BM + tl.arange(0, BM)
    o = tl.program_id(1)*BO + tl.arange(0, BO)
    r = tl.arange(0, 128)
    acc = tl.full((BM, BO), 0, tl.float32)
    for g in tl.range(0, K//128, num_stages=STAGES):
        i = g*128 + r
        x = tl.load(X + m[:, None]*K + i[None, :], m[:, None] < M, 0).to(tl.float32)
        sx = tl.max(tl.abs(x), 1)
        safe_sx = tl.where(sx == 0, 1, sx)
        # Explicit division, ties-to-even. Avoid approximate reciprocal changing counts.
        z = tl.div_rn(x, safe_sx[:, None])
        q = 512.0*(1.0+z)
        base = tl.floor(q)
        fraction = q-base
        integer = base.to(tl.int32)
        increment = (fraction > 0.5) | ((fraction == 0.5) & ((integer & 1) != 0))
        nx = integer + increment.to(tl.int32)
        bit = i*11
        word, shift = bit//32, bit%32
        lo = tl.load(W + o[:, None]*WORDS + word[None, :], o[:, None] < O, 0).to(tl.uint32)
        hi = tl.load(W + o[:, None]*WORDS + (word+1)[None, :],
                     (o[:, None] < O) & ((word+1)[None, :] < WORDS) & (shift[None, :] > 21), 0).to(tl.uint32)
        nw = ((lo >> shift[None, :]) | tl.where(shift[None, :] > 21,
              hi << ((32-shift[None, :]) % 32), 0)) & 2047
        nw = nw.to(tl.int32)
        a = (tl.maximum(0, nw[None, :, :] + nx[:, None, :] - 1024)
             + tl.minimum(nw[None, :, :], nx[:, None, :])) // 2
        d = 1024 - nw[None, :, :] - nx[:, None, :] + a
        p = (2*(a+d)).to(tl.float32)/1024.0 - 1.0
        psum = tl.sum(p, 2)
        sw = tl.load(S + o*(K//128) + g, o < O, 0)
        acc += (psum * sx[:, None]) * sw[None, :]
    bias = tl.load(B+o, o < O, 0)
    tl.store(Y + m[:, None]*O + o[None, :], acc+bias[None, :],
             (m[:, None] < M) & (o[None, :] < O))

def linear(x, packed, scales, bias, stages=1):
    if not x.is_cuda:
        raise ValueError('Triton backend requires CUDA')
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError('use float16 or float32 activations')
    if stages not in (1, 2, 3, 4):
        raise ValueError('stages must be 1, 2, 3, or 4')
    shape = x.shape[:-1]
    x = x.contiguous().view(-1, x.shape[-1])
    m, k = x.shape
    o = scales.shape[0]
    y = torch.empty((m, o), device=x.device, dtype=x.dtype)
    if m:
        bm, bo = (1, 8) if m == 1 else (4, 4)
        _linear[(triton.cdiv(m, bm), triton.cdiv(o, bo))](
            x, packed, scales, bias, y, k, o, packed.shape[1], bm, bo, m,
            stages, num_warps=4, num_stages=stages, enable_fp_fusion=False)
    return y.reshape(*shape, o)
