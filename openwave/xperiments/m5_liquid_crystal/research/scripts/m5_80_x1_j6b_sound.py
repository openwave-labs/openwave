# M5.80, J-6
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j6b_sound.py
"""J-6, second discriminator: squared sound speed at the surface and at the center of the heaviest star, against p.230 (0.534 to 0.859), and gauges of the calibration's own rounding."""
import io,contextlib,numpy as np
src=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'m5_80_x1_j6_stars.py'),encoding='utf8').read().split('# calibration')[0]
exec(src)
from scipy.interpolate import CubicSpline as CS
def cs(c,e0,S0=None,g=2/3):
    n0,_,run,hm,Mm=star(c,e0,S0,g); N=np.geomspace(.5*c[1],14*c[1],2500)
    E=np.array([esym(n,c)+e0+(beta(n,c,S0,g)[0] if S0 else 0) for n in N]); sp=CS(N,E); d,dd=sp.derivative(),sp.derivative(2)
    mu=lambda n:sp(n)+n*d(n); c2=lambda n:n*(2*d(n)+n*dd(n))/mu(n)
    nc=brentq(lambda n:np.log(mu(n)/mu(n0))-hm,n0,13*c[1]); return float(c2(n0)),float(c2(nc)),nc
print("INPUT to compare: c_s^2 = 0.534 to 0.859 (p.230)")
print("electrons  gamma 2/3: surface %.3f center %.3f (n_c=%.3f)"%cs(P90,-227.1,32.02))
print("electrons  gamma 1  : surface %.3f center %.3f (n_c=%.3f)"%cs(P90,-226.7,32.02,1.))
print("symmetric           : surface %.3f center %.3f (n_c=%.3f)"%cs(P90,-227.1))
print("calibration rounding: ns(L14) 0.2425 to 0.2435, e0 57.5 to 58.5, 2.629(5e-4)")
el=star(P90,-227.1,32.02)[4]; sy=star(P90,-227.1)[4]
v=[star((L14[0],n),e)[4]/m for n in(.2425,.2435) for e in(57.5,58.5) for m in(2.6285,2.6295)]
print("  electrons %.3f to %.3f ; symmetric %.3f to %.3f ; printed 3.14 is 3.135 to 3.145, p.230 prints 3.1411"%(el/max(v),el/min(v),sy/max(v),sy/min(v)))
print("FAILING INPUT rest mass left out: surface %.2f"%cs(P90,-1120.1)[0],"FLAGGED (above 1)")
