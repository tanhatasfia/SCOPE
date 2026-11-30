import hashlib
import json
import random
from pathlib import Path
import torch

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def texts(path):
    p = Path(path)
    if p.suffix == '.jsonl':
        result = [json.loads(line)['text'] for line in p.read_text().splitlines() if line.strip()]
    else:
        result = [p.read_text()]
    if not result or not any(t.strip() for t in result):
        raise ValueError('empty text corpus')
    return result

def calibration_windows(tokenizer, documents, sequences=16, length=2048, seed=42):
    rng = random.Random(seed)
    windows, hashes = [], []
    # Uniform document sampling without silently padding or reusing short documents.
    eligible = []
    for text in documents:
        ids = tokenizer(text, add_special_tokens=False)['input_ids']
        if len(ids) >= length:
            eligible.append((ids, digest(text)))
    if not eligible:
        raise ValueError(f'need at least one training document of {length} tokens')
    for _ in range(sequences):
        ids, h = rng.choice(eligible)
        start = rng.randrange(len(ids)-length+1)
        windows.append(torch.tensor(ids[start:start+length], dtype=torch.long).unsqueeze(0))
        hashes.append(h)
    return windows, sorted(set(hashes))

def evaluation_windows(tokenizer, documents, length=2048, limit=None):
    # Standard concatenated, nonoverlapping windows; final short window discarded.
    ids = tokenizer('\n\n'.join(documents), add_special_tokens=False)['input_ids']
    total = len(ids)//length
    if limit is not None:
        total = min(total, limit)
    if not total:
        raise ValueError('evaluation corpus has no complete context window')
    return [torch.tensor(ids[i*length:(i+1)*length], dtype=torch.long).unsqueeze(0)
            for i in range(total)]
