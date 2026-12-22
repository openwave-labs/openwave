# symbolic check that n(r), the two radial equations and the term densities follow from the functional
import sympy as sp
x, y, z = X = sp.symbols('x y z', real=True)
r = sp.symbols('r', positive=True)
c, m, M = sp.symbols('c m M', positive=True)
F = sp.Function('F')
w = sp.Function('w')
S, C, P = sp.symbols('S C P', real=True)   # sin F, cos F, F'
tau = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]

# U = cos F + i sin F xhat.tau; derivatives by the chain rule, d_i r = x_i / r, at a generic direction
pt = dict(zip(X, [2*r/7, 3*r/7, 6*r/7]))
R = sp.sqrt(x*x + y*y + z*z)
h = sum((X[i]/R*tau[i] for i in range(3)), sp.zeros(2))
hat = h.subs(pt).applyfunc(sp.simplify)
dh = [h.diff(v).subs(pt).applyfunc(sp.simplify) for v in X]
xh = [sp.Rational(k, 7) for k in (2, 3, 6)]
one = sp.eye(2)
u, ud = C*one + sp.I*S*hat, C*one - sp.I*S*hat
dU = [xh[i]*P*(-S*one + sp.I*C*hat) + sp.I*S*dh[i] for i in range(3)]
dUd = [xh[i]*P*(-S*one - sp.I*C*hat) - sp.I*S*dh[i] for i in range(3)]
L = [ud*d for d in dU]


def red(e):
    return sp.factor(sp.rem(sp.expand(e), C**2 + S**2 - 1, C))


n = -sum(sp.LeviCivita(i, j, k)*(L[i]*L[j]*L[k]).trace()
         for i in range(3) for j in range(3) for k in range(3))/(24*sp.pi**2)
print('n(r)            =', red(n))
print('(1/4) sum Tr    =', red(sum((dUd[i]*dU[i]).trace() for i in range(3))/4))
print('(1/2) Tr(1-U)   =', red((one - u).trace()/2))

f, v = F(r), w(r)
nr = -f.diff(r)*sp.sin(f)**2/(2*sp.pi**2*r**2)
g = 2*sp.pi**2*c
lag = r**2*(f.diff(r)**2/2 + sp.sin(f)**2/r**2 + m**2*(1 - sp.cos(f))
            - v.diff(r)**2/2 - M**2*v**2/2 + g*v*nr)


def EL(q):
    return sp.diff(lag, q) - sp.diff(sp.diff(lag, q.diff(r)), r)


eF = f.diff(r, 2) + 2/r*f.diff(r) - sp.sin(2*f)/r**2 - m**2*sp.sin(f) - c*v.diff(r)*sp.sin(f)**2/r**2
ew = v.diff(r, 2) + 2/r*v.diff(r) - M**2*v - c*f.diff(r)*sp.sin(f)**2/r**2
print('EL_F + r^2*eqF  =', sp.simplify(sp.expand(sp.expand_trig(EL(f) + r**2*eF))))
print('EL_w - r^2*eqw  =', sp.simplify(sp.expand(EL(v) - r**2*ew)))
print('w eq. - printed =', sp.simplify(v.diff(r, 2) + 2/r*v.diff(r) - M**2*v + g*nr - ew))
