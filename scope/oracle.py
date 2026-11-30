
import numpy as np

N = 1024
G = 128

def encode(v):
    v = np.asarray(v, dtype=np.float32)
    if v.shape[-1] % G:
        raise ValueError('last dimension must be divisible by 128')
    z = v.reshape(*v.shape[:-1], -1, G)
    s = np.max(np.abs(z), axis=-1)
    normalized = z / np.where(s[..., None] == 0, 1, s[..., None])
    # ties to even, matching torch.round and Triton nearbyint
    n = np.rint((N / 2) * (1 + normalized)).clip(0, N).astype(np.int32)
    return n.reshape(v.shape), s

def product(nw, nx):
    nw, nx = np.asarray(nw, dtype=np.int32), np.asarray(nx, dtype=np.int32)
    a = (np.maximum(0, nw + nx - N) + np.minimum(nw, nx)) // 2
    d = N - nw - nx + a
    return 2 * (a + d).astype(np.float32) / N - 1

def pack11(counts):
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] % G:
        raise ValueError('expected [outputs, inputs], inputs divisible by 128')
    if not np.issubdtype(counts.dtype, np.integer) or np.any((counts < 0) | (counts > N)):
        raise ValueError('integer counts must be in [0,1024]')
    rows, k = counts.shape
    words = np.zeros((rows, (11*k + 31)//32), dtype=np.uint32)
    for i in range(k):
        bit = 11*i
        word, shift = divmod(bit, 32)
        v = counts[:, i].astype(np.uint32)
        words[:, word] |= v << np.uint32(shift)
        if shift > 21:
            words[:, word+1] |= v >> np.uint32(32-shift)
    return words

def unpack11(words, k):
    words = np.asarray(words, dtype=np.uint32)
    result = np.empty((words.shape[0], k), dtype=np.int32)
    for i in range(k):
        word, shift = divmod(11*i, 32)
        v = words[:, word] >> np.uint32(shift)
        if shift > 21:
            v |= words[:, word+1] << np.uint32(32-shift)
        result[:, i] = v & np.uint32(2047)
    return result

def linear(x, words, scales, bias=None):
    x = np.asarray(x, dtype=np.float32)
    shape, k = x.shape[:-1], x.shape[-1]
    nx, sx = encode(x.reshape(-1, k))
    nw = unpack11(words, k)
    y = np.zeros((len(nx), len(nw)), dtype=np.float32)
    for g in range(k//G):
        sl = slice(g*G, (g+1)*G)
        p = product(nw[None, :, sl], nx[:, None, sl]).sum(-1)
        y += p * sx[:, g, None] * scales[None, :, g]
    if bias is not None:
        y += bias
    return y.reshape(*shape, len(nw))
