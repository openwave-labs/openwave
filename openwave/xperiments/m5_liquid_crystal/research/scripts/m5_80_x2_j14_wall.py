# M5.80, J-14
# refutation attempt 2
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x2_j14_wall.py
"""J-14: wall of the even pin. Bogomolny integral, a relaxed chain, and the headless case."""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
F,m=92.2,138.04 # p. 9
sig=lambda V,b=np.pi: F*F*m*quad(lambda f:np.sqrt(2*V(f)),0,b)[0]   # E = F^2 m int (f'^2/2 + V)
ev=lambda f:.5*np.sin(f)**2; b2=lambda f:.5*(np.sin(f)**2+.2466*np.sin(f)**4); od=lambda f:1-np.cos(f)
for n,V,b in (("even pin",ev,np.pi),("B2, chi 0.2466",b2,np.pi),("odd pin, closed turn 0 to 2 pi",od,2*np.pi)): print(f"{n}: tension {sig(V,b):.4e} MeV^3, cube root {sig(V,b)**(1/3):.1f} MeV")
print("printed 2 F^2 m =",2*F*F*m,"cube root",(2*F*F*m)**(1/3),"; (133)^3 p. 134")
# V-70: 0.93 MeV, and 0.044 MeV for its surface density
for w in (.93,.044): print(f"over the limit ({w} MeV)^3 of V-70: {2*F*F*m/w**3:.1e}")
# headless u: relax a chain of LINES (projectors P = u u^T) with a half turn, energy built from P only
N,L=801,16.; x=np.linspace(-L/2,L/2,N); h=x[1]-x[0]; rng=np.random.default_rng(0)
def relax(end,steps=60000):
    u=np.zeros((N,4)); f=np.pi*(x+L/2)/L if end<0 else 1.2*np.exp(-x**2)
    u[:,0],u[:,1]=np.cos(f),np.sin(f); u[1:-1]+=.05*rng.normal(size=(N-2,4)); u/=np.linalg.norm(u,axis=1)[:,None]
    u[0]=[1,0,0,0]; u[-1]=[end,0,0,0]
    u*=rng.choice([-1,1],size=N)[:,None]                    # the sign of u is erased at every site
    for it in range(steps):                                 # E = sum (1 - tr P_i P_j)/(2h) + h (1 - P00)/2
        a=(u[1:]*u[:-1]).sum(1)[:,None]; g=np.zeros_like(u)
        g[:-1]-=a*u[1:]/h; g[1:]-=a*u[:-1]/h; g[:,0]-=h*u[:,0]
        g-=(g*u).sum(1)[:,None]*u; g[0]=g[-1]=0; u-=.4*h*g; u/=np.linalg.norm(u,axis=1)[:,None]
    a=(u[1:]*u[:-1]).sum(1); loop=int(np.sign(a).prod()*np.sign((u[-1]*u[0]).sum()))
    return ((1-a**2)/(2*h)).sum()+h*(.5*(1-u[:,0]**2)).sum(), loop, np.allclose(np.outer(u[0],u[0]),np.outer(u[-1],u[-1]))
e,c,same=relax(-1); print(f"headless chain with a half turn: both ends the same line {same}, loop class {c}, relaxed tension {e:.4f} F^2 m (Bogomolny value 2)")
e,c,same=relax(+1); print(f"failing input, a headless chain without the half turn: both ends the same line {same}, loop class {c}, relaxed tension {e:.4f} F^2 m:", "FLAGGED, no wall" if e<1e-3 else "NOT FLAGGED")
# transverse stability of f' = sin f: -d2 + 1 - 2 sech^2
xs=np.linspace(-15,15,6001); dx=xs[1]-xs[0]; w=eigh_tridiagonal(2/dx**2+1-2/np.cosh(xs)**2,-np.ones(6000)/dx**2,select="i",select_range=(0,1))[0]
print("transverse fluctuations of the half-turn wall, lowest two eigenvalues / m^2:",w.round(4),"(none negative)")
