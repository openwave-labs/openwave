# M5.80, F-5
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r05_quartic.py
"""F-5: coefficient of the printed quartic (eq. (10), p. 33) on M = u u^T against Skyrme's term."""
import numpy as np, sympy as sp
print("inputs: (1/32 e_S^2) tr[D M, D M]^2 (p. 33); l2 = -l1 = 1/4 e_S^2 (p. 41); e_S = 8.7 (p. 34); spectrum (g, 1, eps +- delta/2), g > 1 > eps (p. 10)")
print("derivation: M = u u^T, u.u = 1, a = d_mu u, b = d_nu u, a.u = b.u = 0. d_mu M = a u^T + u a^T. [d_mu M, d_nu M] = a b^T - b a^T. tr of its square = 2[(a.b)^2 - a^2 b^2].")
r=np.random.default_rng(80); pa=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1,-1]).astype(complex)]
def one(l0=1.,l1=0.):
    u=r.normal(size=4);u/=np.linalg.norm(u);d=r.normal(size=(2,4));d-=np.outer(d@u,u)
    dM=[(l0-l1)*(np.outer(x,u)+np.outer(u,x)) for x in d]; C=dM[0]@dM[1]-dM[1]@dM[0]
    mat=lambda w:w[0]*np.eye(2)+1j*sum(w[i+1]*pa[i] for i in range(3))
    U=mat(u); L=[U.conj().T@mat(x) for x in d]; S=L[0]@L[1]-L[1]@L[0]
    br=(d[0]@d[1])**2-(d[0]@d[0])*(d[1]@d[1])
    return np.trace(C@C)/br, np.trace(S@S).real/br
v=np.array([one() for _ in range(200)]); print("tr[dM,dM]^2 / bracket:",v[:,0].min(),v[:,0].max()," tr[U^-1 dU,..]^2 / bracket:",v[:,1].min(),v[:,1].max())
print("bracket = (q_mu.q_nu)^2 - q_mu^2 q_nu^2. Printed term: 2/32 = 1/16; Skyrme's: 8/32 = 1/4 (in units 1/e_S^2). With <dU_mu dU_nu^+> = 2 q_mu.q_nu, (l2/4)<..>^2 = l2 (q_mu.q_nu)^2, so l2 = 1/16 e_S^2 against 1/4 e_S^2: factor",v[0,1]/v[0,0])
print("gap of eigenvalues that restores 1/4: gap^4 = 4, gap =",4**.25,"; test:",one(4**.25,0)[0],"(needs 8)")
print("with a physical spectrum the factor is gap^4/4: g = 17, eps ~ 0 (p. 34 bound): %.3g"%(17**4/4))
print("e_S that the printed form would need for l2 = 0.00331 (K-4): %.2f, against 8.69"%(1/np.sqrt(16*.0033073)))
print("eq. (11), p. 35, at the vacuum z = 1, S = 0: (F^2/2)(b4/4) x 2 bracket = F^2 b4/4 bracket, so l2 = F^2 b4/4; p. 36 gives b4 only as 'e_S = 8.7'")
u=np.array([1.,0,0,0]);d=np.array([[0,1.,0,0],[0,2.,0,0]]); dM=[np.outer(x,u)+np.outer(u,x) for x in d]; C=dM[0]@dM[1]-dM[1]@dM[0]
print("FAILING INPUT, parallel gradients (no Skyrme term): commutator",abs(C).max(),"-> no ratio, flagged",abs(C).max()==0)
bad=one(2**.5,0)[0]/one()[0]; print("FAILING INPUT, eigenvalue sqrt 2 passed as 1: ratio",bad,"flagged",abs(bad-1)>.1)
