#!/usr/bin/env python3
import argparse
import time
import torch
from scope.data import texts, calibration_windows, evaluation_windows
from scope.experiment import (load_model, calibrate, perplexity, save_json,
                              environment, read_corrections)
from scope.model import replace


def main():
    p = argparse.ArgumentParser(description='SCOPE calibration, quality and accuracy tests')
    p.add_argument('action', choices=['calibrate','ppl','tasks'])
    p.add_argument('--model', required=True, help='HF ID or local LLaMA model directory')
    p.add_argument('--revision', default='main', help='prefer a fixed model commit')
    p.add_argument('--device', default='cuda')
    p.add_argument('--backend', choices=['torch','triton'], default='triton')
    p.add_argument('--mode', choices=['fp16','ct','ct-corrected'], default='ct-corrected')
    p.add_argument('--data', help='UTF-8 .txt or JSONL with text fields; training for calibration')
    p.add_argument('--corrections', default='results/corrections.pt')
    p.add_argument('--output', default='results/result.json')
    p.add_argument('--seq-len', type=int, default=2048)
    p.add_argument('--sequences', type=int, default=16)
    p.add_argument('--positions', type=int, default=128)
    p.add_argument('--max-windows', type=int)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fuse', action='store_true')
    p.add_argument('--stages', type=int, choices=[1,2,3,4], default=1)
    p.add_argument('--tasks', default='mmlu,piqa,arc_challenge')
    p.add_argument('--limit', type=float, help='debug task limit; omit for reported results')
    args = p.parse_args()
    if args.action != 'tasks' and not args.data:
        p.error('--data is required for calibration/perplexity')
    torch.manual_seed(args.seed)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA unavailable; use --device cpu --backend torch for small smoke tests')
    if args.backend == 'triton' and not args.device.startswith('cuda'):
        p.error('Triton requires CUDA')
    model, tok = load_model(args.model, args.device, args.revision)
    docs = texts(args.data) if args.data else None
    meta = dict(arguments=vars(args), environment=environment(),
                model_commit=getattr(model.config, '_commit_hash', None))
    start = time.time()
    if args.action == 'calibrate':
        windows, hashes = calibration_windows(tok, docs, args.sequences, args.seq_len, args.seed)
        corr, stats = calibrate(model, windows, args.positions, args.seed, args.backend, args.stages)
        from pathlib import Path
        Path(args.corrections).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=args.model, revision=args.revision, N=1024, group_size=128,
                        corrections=corr, document_hashes=hashes, seed=args.seed,
                        sequences=args.sequences, positions=args.positions,
                        seq_len=args.seq_len), args.corrections)
        meta['calibration'] = stats
    else:
        if args.mode != 'fp16':
            corr = (read_corrections(args.corrections, args.model, args.revision, docs)
                    if args.mode == 'ct-corrected' else None)
            replace(model, corr, args.backend, args.stages, args.fuse)
            if args.device.startswith('cuda'):
                torch.cuda.empty_cache()
        if args.action == 'ppl':
            windows = evaluation_windows(tok, docs, args.seq_len, args.max_windows)
            meta['metrics'] = perplexity(model, windows)
        else:
            from lm_eval import evaluator
            from lm_eval.models.huggingface import HFLM
            adapter = HFLM(pretrained=model, tokenizer=tok, batch_size=1,
                           max_length=args.seq_len)
            results = {}
            for task in args.tasks.split(','):
                fewshot = 5 if task.strip() == 'mmlu' else 0
                results[task] = evaluator.simple_evaluate(
                    model=adapter, tasks=[task.strip()], num_fewshot=fewshot,
                    batch_size=1, limit=args.limit, random_seed=args.seed,
                    numpy_random_seed=args.seed, torch_random_seed=args.seed,
                    fewshot_random_seed=args.seed)
            meta['metrics'] = results
    meta['seconds'] = time.time()-start
    save_json(args.output, meta)
    print(f'Saved {args.output}')

if __name__ == '__main__':
    main()
