
import argparse
import json
import statistics
import torch
from scope.core import CTLinear
from scope.model import FusedGroup
from scope.experiment import environment, save_json


def measure(fn,warmup,repeats,trials):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    values=[]
    for _ in range(trials):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats): fn()
        end.record();end.synchronize()
        values.append(start.elapsed_time(end)*1000/repeats)
    return dict(median_us=statistics.median(values),trial_us=values)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model-size',choices=['7b','13b'],default='7b')
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--repeats',type=int,default=100)
    p.add_argument('--trials',type=int,default=5)
    p.add_argument('--output',default='results/benchmark.json')
    a=p.parse_args()
    if not torch.cuda.is_available(): p.error('CUDA required')
    if min(a.warmup,a.repeats,a.trials)<1: p.error('timing counts must be positive')
    torch.manual_seed(42)
    h,f,blocks=(4096,11008,32) if a.model_size=='7b' else (5120,13824,40)
    # LLaMA-2 7B/13B: q,k,v all have hidden_size outputs (no GQA).
    groups={'qkv':(h,[h,h,h]),'o':(h,[h]),'gate_up':(h,[f,f]),'down':(f,[h])}
    table={}
    with torch.inference_mode():
        for label,(k,widths) in groups.items():
            x=torch.randn(1,k,device='cuda',dtype=torch.float16)
            layers=[torch.nn.Linear(k,o,bias=False,device='cuda',dtype=torch.float16) for o in widths]
            ct=[CTLinear.from_linear(l,backend='triton') for l in layers]
            group=FusedGroup(ct)
            # Check outputs before timing. Calibration is not needed to compare backends.
            checks=[]
            for l in ct:
                l.backend='torch';ref=l(x);l.backend='triton'
                for stages in (1,4):
                    l.stages=stages
                    got=l(x)
                    torch.testing.assert_close(got,ref,rtol=2e-3,atol=2e-3)
                    checks.append(float((got-ref).abs().max()))
                l.stages=1
            functions={
                'fp16_separate': lambda: [l(x) for l in layers],
                'ct_packed_separate': lambda: [l(x) for l in ct],
                'ct_packed_fused_stages1': lambda: group.linear(x),
            }
            record={name:measure(fn,a.warmup,a.repeats,a.trials) for name,fn in functions.items()}
            group.linear.stages=4
            record['ct_packed_fused_stages4']=measure(lambda:group.linear(x),a.warmup,a.repeats,a.trials)
            record['max_abs_error_vs_reference']=max(checks)
            table[label]=record
            del ct,group,layers,x
        variants=('fp16_separate','ct_packed_separate','ct_packed_fused_stages1','ct_packed_fused_stages4')
        totals={v:blocks*sum(r[v]['median_us'] for r in table.values()) for v in variants}
        speedups={v:totals['fp16_separate']/total for v,total in totals.items()}
    save_json(a.output,dict(environment=environment(),arguments=vars(a),groups=table,
                            estimated_sum_all_blocks_us=totals,speedup=speedups,
                            input_type='synthetic normal FP16 activations and random weights',
                            scope='projection-only; representative block latency multiplied by block count; excludes attention, KV cache and model forward',
                            pipeline='compiler hint only; explicit four-slot schedule not implemented'))
    print(json.dumps(speedups,indent=2))

if __name__=='__main__': main()
