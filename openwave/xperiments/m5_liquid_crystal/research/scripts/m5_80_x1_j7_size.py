# M5.80, J-7
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j7_size.py
"""J-7. Own route: least Coulomb energy at fixed rms by a direct numerical minimization over nonnegative shells, no profile assumed."""
import numpy as np, math
from scipy.optimize import minimize
from scipy.stats import norm
hc=(2*782.65**2*1578.9/15.867**2)**(1/3); al=1/137.035999177
print("INPUTS: 0.012(6) fm^2 (p.66); 0.15 fm at 95 %%, 4.4 MeV (pp.9, 19); alpha V-58; hbar c = %.3f MeV fm from K=1578.9, g=15.867, m=782.65 (pp.31, 230, 256)"%hc)
for n,p in(('one-sided',.95),('two-sided',.975)):
    k=norm.ppf(p); print("%s 95 %%: r <= %.4f fm ; over the last digit %.4f to %.4f"%(n,math.sqrt(.012+k*.006),math.sqrt(.0115+k*.0055),math.sqrt(.0125+k*.0065)))
# shells at r_i with weights q_i^2-normalized: E = 1/2 sum q_i q_j / max(r_i,r_j), constraint sum q=1, sum q r^2 = 1
n=120; r=np.linspace(.01,2.2,n); K=1/np.maximum.outer(r,r)
from scipy.optimize import LinearConstraint
f=lambda q:.5*q@K@q; g=lambda q:K@q
C=LinearConstraint(np.vstack([np.ones(n),r**2]),[1,1],[1,1])
q0=np.exp(-r**2*1.2)*r**2; q0/=q0.sum()
res=minimize(f,q0,jac=g,constraints=[{'type':'eq','fun':lambda q:q.sum()-1,'jac':lambda q:np.ones(n)},{'type':'eq','fun':lambda q:q@r**2-1,'jac':lambda q:r**2}],bounds=[(0,1)]*n,method='SLSQP',options={'maxiter':1500,'ftol':1e-13})
c=res.fun; q=res.x
print("least energy * rms / (alpha hbar c) = %.5f (numerical, %s); uniform ball (3/5)^(3/2) = %.5f"%(c,res.success,.6**1.5))
inside=(r>.2)&(r<1.15); d=q[inside]/r[inside]**2; print("density q/r^2 of the minimum between 0.2 and 1.15 rms: spread %.1f %%, charge beyond 1.35 rms: %.4f (ball ends at %.3f)"%(100*d.std()/d.mean(),q[r>1.35].sum(),math.sqrt(5/3)))
for x in(.15,.17,.148,.154): print("floor at rms %.3f fm: %.2f MeV"%(x,.6**1.5*al*hc/x))
print("without a value of alpha the floor is only 0.4648 alpha hbar c / r: a second measured input enters")
e=.6*al*hc/.15; print("FAILING INPUT ball radius for rms: %.2f MeV against 4.4:"%e,"FLAGGED" if abs(e-4.4)>.1 else "MISSED")
