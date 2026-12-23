# M5.80, F-1
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_f01_power.py
"""F-1: logarithmic derivative of the even pin's mass, equation (1) p.9 and the formula of p.10."""
import numpy as np, sympy as sp
c,v,w,g,l,f,fn=sp.symbols('c v w g lambda f f_n',positive=True)
m2=2*c*(v**2-w)*(g**2-l**2)*(1/f**2+1/fn**2)
print("inputs: m_b^2 = 2c(v^2-w)(g^2-lambda_b^2)(f_pi^-2+f_n^-2), p.10; N_vac=(v^2-w)nn^T+w 1, eq.(1) p.9; F_pi=92.2 MeV p.9, v=246 GeV p.10")
P=sp.simplify(v*sp.diff(sp.log(m2),v)/2); print("  d ln m/d ln v at fixed c, g, w, f_n:",P)
P2=sp.simplify(v*sp.diff(sp.log(m2.subs(fn,v)),v)/2); print("  with f_n = v:",P2)
# independent of the printed formula: linearize -c tr(M^2 N) numerically
def mass(vv,ww,F=92.2,gg=3.,lb=1.):
    def V(a,b):
        u=np.array([np.cos(a),np.sin(a)]); e=np.array([-np.sin(a),np.cos(a)]); n=np.array([np.cos(b),np.sin(b)])
        M=gg*np.outer(u,u)+lb*np.outer(e,e); N=(vv*vv-ww)*np.outer(n,n)+ww*np.eye(2); return -np.trace(M@M@N)
    h=1e-3; k=(V(h,0)-2*V(0,0)+V(-h,0))/h**2; return np.sqrt(k*(1/F**2+1/vv**2))
v0=246e3
for r in(0,.01,.1,.5,.9):
    e=1e-4; s=(np.log(mass(v0*(1+e),r*v0**2))-np.log(mass(v0*(1-e),r*v0**2)))/(np.log(1+e)-np.log(1-e))
    print("  w/v^2=%.2f: numerical power %.5f, v^2/(v^2-w)=%.5f, over the odd pin's 1/2: %.4f"%(r,s,1/(1-r),2*s))
e=1e-4; s=(np.log(mass(v0*(1+e),.1*(v0*(1+e))**2))-np.log(mass(v0*(1-e),.1*(v0*(1-e))**2)))/(2*e); print("  w moving as v^2 (w/v^2=0.1): power %.5f"%s)
print("  w is a vacuum value of a general N. For N = nn^T, 'minimally' on p.9 and the pin of Table 6 'c tr(M^2 nn^T)', the matrix has rank one: w = 0, power 1")
print("  pages that set w = 0 in words: none found (searches 'w = 0', 'v^2 - w'); w occurs on pp.9 and 10 only")
r=.1; print("FAILING INPUT, the claim 'power 1 for every w' at w/v^2=0.1: %.4f -> %s"%(1/(1-r),"flagged" if abs(1/(1-r)-1)>1e-3 else "NOT FLAGGED"))
