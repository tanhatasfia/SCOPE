
import argparse
import math
import torch
from scope.core import CTLinear,encode,product,unpack11
from scope.model import projections
from scope.data import texts,evaluation_windows
from scope.experiment import load_model,read_corrections,environment,save_json

class Moments:
    def __init__(self): self.n=0;self.absolute=0.;self.square=0.
    def add(self,error):
        e=error.double()
        self.n+=e.numel();self.absolute+=e.abs().sum().item();self.square+=e.square().sum().item()
    def result(self):
        return dict(count=self.n,mae=self.absolute/self.n,rmse=math.sqrt(self.square/self.n))

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--revision',default='main')
    p.add_argument('--data',required=True,help='held-out text, disjoint from calibration')
    p.add_argument('--corrections',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--backend',choices=['triton','torch'],default='triton')
    p.add_argument('--max-windows',type=int,default=4)
    p.add_argument('--seq-len',type=int,default=2048)
    p.add_argument('--positions',type=int,default=8)
    p.add_argument('--multiplication-samples',type=int,default=4096)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',default='results/heldout_errors.json')
    a=p.parse_args()
    if min(a.max_windows,a.positions,a.multiplication_samples)<1 or a.positions>a.seq_len:
        p.error('positive sample counts required, positions <= seq-len')
    torch.manual_seed(a.seed)
    model,tok=load_model(a.model,a.device,a.revision)
    docs=texts(a.data)
    corr=read_corrections(a.corrections,a.model,a.revision,docs)
    windows=evaluation_windows(tok,docs,a.seq_len,a.max_windows)
    cache={}; stats={};hooks=[];current={}
    device=next(model.parameters()).device
    for key,_,_,layer in projections(model):
        stats[key]={name:Moments() for name in ['multiplication','linear_uncorrected','linear_corrected']}
        def hook(module,args,key=key):
            x=args[0].reshape(-1,module.in_features)[current['positions']]
            if key not in cache:
                cache[key]=CTLinear.from_linear(module,backend=a.backend)
            ct=cache[key]
            target=torch.nn.functional.linear(x,module.weight,module.bias).float()
            estimate=ct(x).float()
            stats[key]['linear_uncorrected'].add(estimate-target)
            stats[key]['linear_corrected'].add(estimate+corr[key].to(device)-target)
            nx,sx=encode(x)
            t=torch.randint(len(x),(a.multiplication_samples,),device=device)
            o=torch.randint(module.out_features,(a.multiplication_samples,),device=device)
            i=torch.randint(module.in_features,(a.multiplication_samples,),device=device)
            nw=unpack11(ct.packed,module.in_features)
            approx=product(nw[o,i],nx[t,i])*ct.scales[o,i//128]*sx[t,i//128]
            exact=module.weight[o,i].float()*x[t,i].float()
            stats[key]['multiplication'].add(approx-exact)
        hooks.append(layer.register_forward_pre_hook(hook))
    try:
        for ids in windows:
            current['positions']=torch.randperm(ids.shape[1],device=device)[:a.positions]
            model(ids.to(device),use_cache=False)
    finally:
        for h in hooks:h.remove()
    pooled={name:Moments() for name in ['multiplication','linear_uncorrected','linear_corrected']}
    for s in stats.values():
        for name,m in s.items():
            pooled[name].n+=m.n;pooled[name].absolute+=m.absolute;pooled[name].square+=m.square
    save_json(a.output,dict(environment=environment(),arguments=vars(a),
                            per_projection={k:{n:m.result() for n,m in s.items()} for k,s in stats.items()},
                            pooled={n:m.result() for n,m in pooled.items()},
                            inputs='identical FP16 teacher activations',
                            multiplication='random element triples, denormalized, before correction',
                            correction='FP32 addition to FP16-rounded CT output for diagnostic error'))
    print(a.output)

if __name__=='__main__':main()
