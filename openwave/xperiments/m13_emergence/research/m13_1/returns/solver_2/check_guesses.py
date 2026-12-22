# do other starting profiles lead to another falling solution? (coarse adaptive solves, same equations)
import numpy as np
from math import pi
from scipy.special import erfc
from scipy.integrate import solve_bvp
import solve as s
for name, m in s.SETS.items():
    for a in (0.5, 0.7, 1., 1.5, 2., 2.5, 3., 4.):
        for w0 in (0.1, 0.3, 0.6):
            x = s.mesh(300, 48.); r = np.maximum(x, 1e-5); Y = np.zeros((6, x.size))
            F = pi*(1-x/np.sqrt(x*x+a*a))*np.exp(-m*x*x/(x+3))
            Y[0] = (F-pi*erfc(x))/r; Y[0, 0] = Y[0, 1]; Y[1] = np.gradient(Y[0], x)
            Y[2] = w0*np.exp(-x*x/2); Y[3] = -x*Y[2]; Y[4] = 0.1*np.exp(-x*x/2); Y[5] = -x*Y[4]
            o = solve_bvp(s.make_rhs(m, s.C), s.make_bc(m, 48.), x, Y, S=s.S, tol=1e-6, max_nodes=8000)
            if o.status:
                print(name, a, w0, 'no convergence'); continue
            F, dF, *_ = s.parts(o.x, o.y[0], o.y[1]); e = s.evaluate('A', m, o)
            print(name, a, w0, 'E=%.8f N=%.6f F\'(0)=%.8f falling=%s' % (e['E'], e['N'], dF[0], bool(np.all(dF < 0))), flush=True)
