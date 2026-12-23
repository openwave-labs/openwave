# M5.80, K-3
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k03_chiral.py
"""K-3: chiral constants at tree level."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

import numpy as np
F=(92.2,.05); print("inputs: F=92.2 (p.36); e_S=4.73 (p.35), 4.727 (p.256); M_Z=889, M_H=5000 (p.256); l1bar=-0.4(6), l2bar=4.3(1) (p.41, V-9); gamma 1/3, 2/3 (V-11); M_pi+-=139.57 (p.9); 770 MeV (p.41)")
l2=lambda e:1/(4*e*e)
meet("l2 = 1/(4 e_S^2), e_S=4.73, gate 0.0112",iv(l2,(4.73,.005)),.0112,.00005)
meet("same, e_S=4.727, p.256 0.01119",iv(l2,(4.727,.0005)),.01119,.000005)
one=lambda F,M:F*F/M/M; two=lambda F,M,H:F*F/M/M+F*F/(3*H*H)
MZ=(889,.5); MH=(5000,.5)
meet("shift, one mode F^2/M_Z^2, p.41 0.0107",iv(one,F,MZ),.0107,.00005)
meet("shift, two modes (weights 1 and 1/3), p.256 0.01086",iv(two,F,MZ,MH),.01086,.000005)
meet("same, gate 0.0109",iv(two,F,MZ,MH),.0109,.00005)
meet("l1 left: -l2 + shift, gate -0.0003",iv(lambda a,b:-a+b,(.0112,.00005),(.0109,.00005)),-.0003,.00005)
lr=lambda g,lb,mu:g*(lb+math.log(139.57**2/mu**2))/(32*math.pi**2)
for mu in (547.4,770.): 
    a,b=lr(1/3,-.4,mu),lr(2/3,4.3,mu); print("  mu=%.1f: l1r=%.5f l2r=%.5f ratio l2/l1=%.3f"%(mu,a,b,b/a))
r=[lr(2/3,4.3+j*.1,770)/lr(1/3,-.4+i*.6,770) for i in(-1,0,1) for j in(-1,0,1)]; print("  ratio at 770 MeV over the errors of V-9: %.2f to %.2f"%(min(r),max(r)))
meet("'six times the measured l2' at 770 MeV",iv(lambda x,lb:x/lr(2/3,lb,770),(.0112,.00005),(4.3,.1)),6,.5)
# commutator, equation (10) against equation (11)/Skyrme: random pion gradients, u in S^3, M = top*u u^T (lower eigenvalues 0)
rng=np.random.default_rng(1); q=rng.normal(size=(2,3))   # two directions, q_mu = Im(U^-1 d_mu U)
s=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]]); Lm=[1j*sum(q[m][a]*s[a] for a in range(3)) for m in(0,1)]
C=Lm[0]@Lm[1]-Lm[1]@Lm[0]; skyrme=np.trace(C@C).real/32
u=np.array([1.,0,0,0]); du=[np.r_[0,q[m]] for m in(0,1)]; dM=[np.outer(d,u)+np.outer(u,d) for d in du]; D=dM[0]@dM[1]-dM[1]@dM[0]; tens=np.trace(D@D)/32
inv=(q[0]@q[1])**2-(q[0]@q[0])*(q[1]@q[1])
print("  tr[,]^2/32 in units of ((q1.q2)^2 - q1^2 q2^2): on U^-1 dU %.6f (=1/4), on M=uu^T %.6f (=1/16); ratio %.3f"%(skyrme/inv,tens/inv,skyrme/tens))
print("  so with top eigenvalue 1 and lower 0, (1/32 e_S^2) tr[dM,dM]^2 of equations (10), (6), p.1 gives l2 = 1/(16 e_S^2): at e_S=8.7 %.5f against %.5f"%(1/16/8.7**2,l2(8.7)))
print("  e_S that equation (10) would need for the anchored l2: %.2f; for a gap (g-lambda) the factor is (g-lambda)^4/16: needs g-lambda = %.4f"%(8.7/2,2**.5))
print("FAILING INPUT, 889 -> 950 MeV:"); meet("gate 0.0109",iv(two,F,(950,.5),MH),.0109,.00005)
