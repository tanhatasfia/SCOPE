import json
import math
import platform
import time
from pathlib import Path
import torch
from .core import CTLinear
from .model import projections
from .data import digest


def environment():
    import transformers
    e = dict(python=platform.python_version(), torch=torch.__version__,
             transformers=transformers.__version__, cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    try:
        import triton
        e['triton'] = triton.__version__
    except ImportError:
        e['triton'] = None
    return e


def load_model(name, device='cuda', revision='main'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.float16 if device.startswith('cuda') else torch.float32
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=dtype, attn_implementation='eager')
    if model.config.model_type != 'llama':
        raise ValueError('this package supports Hugging Face LLaMA architecture only')
    model.to(device).eval()
    return model, tok


@torch.inference_mode()
def calibrate(model, windows, positions=128, seed=42, backend='torch', stages=1):
  
    entries = list(projections(model))
    captured = {k: [] for k, _, _, _ in entries}
    hooks = []
    generator = torch.Generator().manual_seed(seed)
    current = {}
    for key, _, _, layer in entries:
        def hook(module, args, key=key):
            x = args[0].reshape(-1, module.in_features)
            captured[key].append(x[current['indices'].to(x.device)].detach().cpu())
        hooks.append(layer.register_forward_pre_hook(hook))
    device = next(model.parameters()).device
    try:
        for ids in windows:
            if positions > ids.shape[1]:
                raise ValueError('positions exceeds calibration context')
            current['indices'] = torch.randperm(ids.shape[1], generator=generator)[:positions]
            model(ids.to(device), use_cache=False)
    finally:
        for handle in hooks:
            handle.remove()
    corrections, stats = {}, {}
    for key, _, _, layer in entries:
        ct = CTLinear.from_linear(layer, backend=backend, stages=stages)
        residual = torch.zeros(layer.out_features, device=device, dtype=torch.float64)
        count = 0
        abs_err, sq_err, elements = 0.0, 0.0, 0
        for samples in captured.pop(key):
            for part in samples.split(8):
                x = part.to(device)
                target = layer(x).float()
                approx = ct(x).float()
                error = target - approx
                residual += error.double().sum(0)
                count += len(x)
                abs_err += error.double().abs().sum().item()
                sq_err += error.double().square().sum().item()
                elements += error.numel()
        corrections[key] = (residual/count).float().cpu()
        stats[key] = dict(tokens=count, uncorrected_mae=abs_err/elements,
                          uncorrected_rmse=math.sqrt(sq_err/elements))
        print(f'calibrated {key}: T={count}, MAE={abs_err/elements:.6g}', flush=True)
        del ct
    return corrections, stats


@torch.inference_mode()
def perplexity(model, windows):
    import torch.nn.functional as F
    total_nll, total_tokens = 0.0, 0
    device = next(model.parameters()).device
    for i, ids in enumerate(windows):
        ids = ids.to(device)
        logits = model(ids, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                               ids[:, 1:].reshape(-1), reduction='sum')
        total_nll += loss.item()
        total_tokens += ids[:, 1:].numel()
        print(f'evaluated {i+1}/{len(windows)} windows', flush=True)
    avg = total_nll/total_tokens
    return dict(perplexity=math.exp(avg) if avg < 709 else float('inf'),
                mean_nll=avg, predicted_tokens=total_tokens, windows=len(windows))


def save_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, default=str)+'\n')


def read_corrections(path, model_name, revision, documents=None):
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if artifact['model'] != model_name or artifact['revision'] != revision:
        raise ValueError('correction model/revision mismatch')
    if artifact['N'] != 1024 or artifact['group_size'] != 128:
        raise ValueError('unsupported correction arithmetic settings')
    if documents is not None:
        overlap = set(artifact['document_hashes']) & {digest(t) for t in documents}
        if overlap:
            raise ValueError('calibration and evaluation contain identical source documents')
    return artifact['corrections']
