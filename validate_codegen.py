
from scope.kernels import _linear
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
import triton
for bm,bo in [(1,8),(4,4)]:
    for stages in [1,4]:
        src=ASTSource(fn=_linear,signature={'X':'*fp16','W':'*i32','S':'*fp32','B':'*fp32','Y':'*fp16'},
                      constexprs={'K':256,'O':19,'WORDS':88,'BM':bm,'BO':bo,'M':5 if bm==4 else 1,'STAGES':stages})
        triton.compile(src,target=GPUTarget('cuda',80,32),
                       options={'num_warps':4,'num_stages':stages,'enable_fp_fusion':False})
        print(f'PASS: offline A100 compilation BM={bm}, BO={bo}, stages={stages}')
