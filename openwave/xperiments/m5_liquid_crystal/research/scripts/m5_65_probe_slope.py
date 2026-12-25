"""M5.65, plan-time probe (2026-12-25): the slope of the quadratic energy per length in the logarithm of the box, on the
analytic lines of class I and K at delta = 0.4, not relaxed, over pi L1 gap^2. Run from the research folder:
python scripts/m5_65_probe_slope.py"""
import os, sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
import numpy as np
sys.path.insert(0, "scripts")
import m5_42_eq42 as Q
import m5_63_s_seeds as S
L1=0.03; d=0.4
for cls,gap in (("I",d),("K",1-d)):
    out=[]
    for half,N in ((9,37),(12,49),(18,73)):
        x=np.linspace(-half,half,N)
        m6=S.row_seed(x,d,cls,0.0)
        mod=Q.Model(N,float(half),delta=d,L1=L1)
        o=mod.evaluate(np.ascontiguousarray(m6).reshape(-1),0.0,need_grad=False,need_I=False)
        out.append((half,o["U2"]/(2*half),o["U4"]/(2*half),o["UV"]/(2*half)))
    for (h1,a,_,_),(h2,b,_,_) in zip(out,out[1:]):
        s=(b-a)/np.log(h2/h1)
        print(cls,"hb",h1,"->",h2,"slope of U2/L in ln(hb) %.5f"%s," over pi L1 d^2 = %.3f"%(s/(np.pi*L1*d*d)), " over pi L1 gap^2 = %.3f"%(s/(np.pi*L1*gap*gap)))
    print(cls,out)
