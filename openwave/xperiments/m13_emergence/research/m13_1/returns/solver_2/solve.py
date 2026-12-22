import json
import numpy as np
from math import pi, sqrt, factorial
from scipy.integrate import solve_bvp
from scipy.special import erf, erfc, spherical_in, spherical_kn

# ---- everything tunable is fixed here ----
TOL = 1e-10                      # solve_bvp tolerance (mesh is NOT adapted: max_nodes = mesh size)
MESHES = [2000, 4000, 8000]      # n in r_j = 20 (j/n)^2
BOXES = [12., 24., 48.]
G = 15.; M = sqrt(3.); C = G/(2*pi**2)
SETS = {'A': 1., 'B': 0.}
DT = [0.01, 0.02, 0.04]; DT_MAIN = 0.02   # steps for K
QMAX, NQP = 60., 60              # Fourier range and number of 16-point panels
BROKEN = 1e-6                    # control criterion, see REPORT.md
SP = sqrt(pi)

# F = pi erfc(r) + r q,  w,  s = r^2 y ; state (q,q',w,w',y,y'), all regular at 0
S = np.diag([0., -4., 0., -2., 0., -4.])
PC = [(-1)**k*2*k/(factorial(k)*(2*k+1)) for k in range(1, 28)]


def Sfun(x):
    """(x - sin x)/x^3"""
    x = np.asarray(x, float)
    small = np.abs(x) < 1
    t = np.where(small, x, 0.)**2
    ser = sum((-1)**k*t**k/factorial(2*k+3) for k in range(10))
    xl = np.where(small, 1., x)
    return np.where(small, ser, (xl-np.sin(xl))/xl**3)


def parts(r, q, dq):
    """F, F', sigma = sin(F)/r, g0 = (pi-F)/r"""
    rs = np.where(r > 0, r, 1.)
    F = pi*erfc(r)+r*q
    dF = -2*SP*np.exp(-r*r)+q+r*dq
    g0 = np.where(r > 0, pi*erf(rs)/rs, 2*SP)-q
    sig = np.where(r <= 1, g0*np.sinc(r*g0/pi), np.sin(F)/rs)
    return F, dF, sig, g0


def make_rhs(m, cF):
    """cF is the c of the F equation; the w and s equations always use C"""
    def rhs(r, Y):
        q, dq, w, dw, y, dy = Y
        F, dF, sig, g0 = parts(r, q, dq)
        rs = np.where(r > 0, r, 1.)
        src = C*dF*sig**2
        dwr = np.where(r > 0, dw/rs, (M*M*w+src)/3)
        r2 = np.minimum(r, 1.)**2
        near = 8*g0**3*Sfun(2*r*g0)+4*SP*(np.polyval(PC[::-1], r2)-np.exp(-r2))
        ro = np.maximum(r, 1.)
        far = np.sin(2*F)/ro**3-SP*np.exp(-ro*ro)*(4-4/ro**2)-2*q/ro**2
        a = np.where(r <= 1, near, far)+m*m*sig+cF*sig**2*dwr
        return np.array([dq, a, dw, M*M*w+src, dy, M*M*y+src])
    return rhs


# ---- behaviour beyond the edge ----
def ser_u(F):
    u = F
    for _ in range(30):
        u = F+u**3/21-2*u**5/385
    return u


def Ftail(m, R, FR, r):
    if m > 0:
        h = np.exp(-m*(r-R))*(m+1/r)/r*R/(m+1/R)
        return FR*h, FR*h*(-m-1/r-1/(r*(m*r+1)))
    u = ser_u(FR)*(R/r)**2
    return u-u**3/21+2*u**5/385, -2*(u-3*u**3/21+10*u**5/385)/r


def part_w(m, R, FR, r):
    """forced power-law parts of w and s (set B; zero for A)"""
    w = dw = s = ds = 0.*np.asarray(r)
    if m == 0:
        a = b = 2*C*(ser_u(FR)*R*R)**3/M**2
        for k in range(4):
            p = 9+2*k
            w = w+a*r**-float(p); dw = dw-p*a*r**-float(p+1); a = a*p*(p-1)/M**2
            p = 7+2*k
            s = s+b*r**-float(p); ds = ds-p*b*r**-float(p+1); b = b*(p*(p+1)-2)/M**2
    return w, dw, s, ds


def make_bc(m, R):
    B0, dB0 = pi*erfc(R), -2*SP*np.exp(-R*R)
    kw = -M-1/R; ks = -M-1/R/(M*R+1)

    def bc(a, b):
        F = B0+R*b[0]; dF = dB0+b[0]+R*b[1]
        wp, dwp, sp, dsp = part_w(m, R, F, R)
        s, ds = R*R*b[4], 2*R*b[4]+R*R*b[5]
        return np.array([a[1], a[3], a[5], dF-Ftail(m, R, F, R)[1],
                         b[3]-dwp-kw*(b[2]-wp), (ds-dsp-ks*(s-sp))/R])
    return bc


def mesh(n, R):
    x = 20*(np.arange(int(np.ceil(sqrt(R/20)*n))+1)/n)**2
    x = x[x < R]
    if R-x[-1] < 0.5*(x[-1]-x[-2]):
        x = x[:-1]
    return np.append(x, R)


def first_guess(m, cF):
    x = mesh(300, 48.); r = np.maximum(x, 1e-5)
    for a in (1.5, 1., 2., 2.5, 3., 0.7):
        F = pi*(1-x/np.sqrt(x*x+a*a))*np.exp(-m*x*x/(x+3))
        Y = np.zeros((6, x.size))
        Y[0] = (F-pi*erfc(x))/r; Y[0, 0] = Y[0, 1]
        Y[1] = np.gradient(Y[0], x)
        Y[2] = 0.3*np.exp(-x*x/2); Y[3] = -x*Y[2]
        Y[4] = 0.1*np.exp(-x*x/2); Y[5] = -x*Y[4]
        o = solve_bvp(make_rhs(m, cF), make_bc(m, 48.), x, Y, S=S, tol=1e-6, max_nodes=20000)
        if o.status == 0:
            F, dF, *_ = parts(o.x, o.y[0], o.y[1])
            if np.all(dF < 0) and np.all(F > 0) and np.all(F <= pi+1e-12):
                print('  guess a=%g accepted, nodes %d' % (a, o.x.size), flush=True)
                return o.sol
        print('  guess a=%g rejected, status %d' % (a, o.status), flush=True)
    return None


def solve(m, n, R, guess, cF=C):
    x = mesh(n, R)
    o = solve_bvp(make_rhs(m, cF), make_bc(m, R), x, guess(x), S=S, tol=TOL, max_nodes=x.size)
    F, dF, *_ = parts(o.x, o.y[0], o.y[1])
    bcr = np.max(np.abs(make_bc(m, R)(o.y[:, 0], o.y[:, -1])))
    ok = (o.status in (0, 1) and o.x.size == x.size and np.all(np.isfinite(o.y))
          and np.all(dF < 0) and np.all(F > 0) and bcr < 1e-9)
    print('  n=%d R=%g nodes=%d status=%d max rms res=%.1e newton its=%d ok=%s'
          % (n, R, x.size, o.status, o.rms_residuals.max(), o.niter, ok), flush=True)
    return o if ok else None


def fields(o, r):
    q, dq, w, dw, y, dy = o.sol(r)
    F, dF, *_ = parts(r, q, dq)
    return F, dF, w, dw, r*r*y, 2*r*y+r*r*dy


def panels(edges, k):
    t, wt = np.polynomial.legendre.leggauss(k); h = np.diff(edges)
    return (edges[:-1, None]+h[:, None]*(t+1)/2).ravel(), (h[:, None]*wt/2).ravel()


def densities(m, r, F, dF, w, dw, s, ds):
    s2 = np.sin(F)**2; v = 4*pi
    return dict(T1=v*(r*r*dF**2/2+s2), T2=v*m*m*r*r*2*np.sin(F/2)**2, T3=v*r*r*dw**2/2,
                T4=v*M*M*r*r*w*w/2, T5=-v*C*w*dF*s2, N=-(2/pi)*dF*s2, I_a=8*pi/3*r*r*s2,
                I_b=8*pi/3*(ds**2+(2/r**2+M*M)*s*s))


def tail_fields(m, o, r):
    R = o.x[-1]
    F, dF, w, dw, s, ds = (float(v[0]) for v in fields(o, np.array([R])))
    f, df = Ftail(m, R, F, r)
    wpR, _, spR, _ = part_w(m, R, F, R); wp, dwp, sp, dsp = part_w(m, R, F, r)
    e = np.exp(-M*(r-R)); hw = (w-wpR)*e*R/r; hs = (s-spR)*e*(1+1/(M*r))/(1+1/(M*R))
    return f, df, wp+hw, dwp+hw*(-M-1/r), sp+hs, dsp+hs*(-M-1/(r*(M*r+1)))


def fourier_E(o, res):
    """E(t) for the carried field. Gradient term: each direction carries T1/3 (spherical) times
    e^{-2t}, e^{2t}, 1. Omega term, w solved again in Fourier space:
    W = (1/2) g^2 int d^3q/(2pi)^3 |n(q)|^2/(|A^-T q|^2+M^2)."""
    R = o.x[-1]
    r, wr = panels(o.x, 5); Fv = fields(o, r); d = -(2/pi)*Fv[1]*np.sin(Fv[0])**2*wr
    rt, wt = panels(np.linspace(R, 8*R, int(7*R)+1), 24); f, df = tail_fields(0., o, rt)[:2]
    r = np.append(r, rt); d = np.append(d, -(2/pi)*df*np.sin(f)**2*wt)
    q, wq = panels(np.linspace(0, QMAX, NQP+1), 16)
    nq = np.array([np.dot(d, np.sinc(k*r/pi)) for k in q])
    c, wc = panels(np.linspace(0, 1, 3), 24); s2 = 1-c*c      # cos(theta), half range
    base = G*G/2/(2*pi)**3*q*q*nq**2*wq

    def E(t):
        a = M*M+q[:, None]**2*(c*c+s2*np.cosh(2*t)); b = q[:, None]**2*s2*np.sinh(2*t)
        ang = 2*(2*pi/np.sqrt(a*a-b*b))@wc
        return res['T1']*(1+2*np.cosh(2*t))/3+res['T2']+base@ang
    return E


def K_fd(E, h):
    """7-point, sixth order second derivative at 0"""
    co = {0: -49/18, 1: 1.5, 2: -3/20, 3: 1/90}
    return sum(v*(E(0.) if k == 0 else E(k*h)+E(-k*h)) for k, v in co.items())/h**2


def K_direct(o, res):
    """second route, r-space second-order perturbation: W'' = -(8/3)T3 + (64 pi/15) int r^2 h chi,
    h = w''-w'/r, chi the l=2 response (-lap_2+M^2) chi = h."""
    r, wr = panels(o.x, 5); q, dq, w, dw = o.sol(r)[:4]
    F, dF, sig, _ = parts(r, q, dq); h = M*M*w+C*dF*sig**2-3*dw/r
    a = (r*r*h*spherical_in(2, M*r)).reshape(-1, 5)
    b = (r*r*h*spherical_kn(2, M*r)).reshape(-1, 5)
    t, wt = np.polynomial.legendre.leggauss(5); H = np.diff(o.x)/2
    V = np.vander(t, 5, increasing=True)
    I = np.array([[(ti**(k+1)-(-1.)**(k+1))/(k+1) for k in range(5)] for ti in t])@np.linalg.inv(V)
    tot = H*(a@wt)
    cum = np.concatenate([[0], np.cumsum(tot)[:-1]])[:, None]+H[:, None]*(a@I.T)
    J = 2*(2*M/pi)*np.sum(H[:, None]*wt*b*cum)
    return 8/3*(res['T1']-res['T3'])+64*pi/15*J


def evaluate(name, m, o):
    r, wr = panels(o.x, 5)
    box = {k: float(np.dot(v, wr)) for k, v in densities(m, r, *fields(o, r)).items()}
    rt, wt = panels(o.x[-1]*2.**(np.arange(0, 81)/4), 40)
    tl = {k: float(np.dot(v, wt)) for k, v in densities(m, rt, *tail_fields(m, o, rt)).items()}
    res = {k: box[k]+tl[k] for k in box}
    res['E'] = res['T1']+res['T2']-res['T3']-res['T4']+res['T5']
    res['_box'], res['_tail'] = box, tl
    if name == 'B':
        E = fourier_E(o, res); ks = [K_fd(E, h) for h in DT]
        res['K'] = ks[DT.index(DT_MAIN)]; res['_K_steps'] = ks; res['_K_direct'] = K_direct(o, res)
        res['_E0_fourier'] = float(E(0.))
    return res


def tests(R):
    return dict(virial=(R['T1']+3*R['T2']-R['T3']-3*R['T4'])/R['T1'],
                w=(R['T5']-2*(R['T3']+R['T4']))/R['T5'], N=R['N']-1)


def st(v):
    if v is None or not np.isfinite(v):
        return 'nan'
    return '%.15f' % v if 1e-2 < abs(v) < 1e4 else '%.16e' % v


KEYS = {'A': ['E', 'T1', 'T2', 'T3', 'T4', 'T5', 'N', 'I_a', 'I_b'],
        'B': ['E', 'T1', 'T2', 'T3', 'T4', 'T5', 'N', 'K'],
        'control': ['E', 'T1', 'T2', 'T3', 'T4', 'T5', 'N']}
LK = {'A': ['E', 'T1', 'N', 'I_a', 'I_b'], 'B': ['E', 'T1', 'N', 'K']}


def residual_check(m, P):
    """printed equations on the SAVED profiles: d/dr by 9-point differences in x=j/4000 (r=20x^2)"""
    r = 20*(np.arange(4001)/4000)**2; j = np.arange(4, 3997)
    co = np.array([1/280, -4/105, 1/5, -4/5, 0, 4/5, -1/5, 4/105, -1/280])*4000

    def d(v):
        return sum(co[k]*v[j+k-4] for k in range(9))/(40*j/4000)
    F, dF, w, dw, rr = P['F'][j], P['dF'][j], P['w'][j], P['dw'][j], r[j]
    s2 = np.sin(F)**2/rr**2
    out = {'dF-F\'': d(P['F'])-dF, 'dw-w\'': d(P['w'])-dw,
           'F eq': d(P['dF'])+2/rr*dF-np.sin(2*F)/rr**2-m*m*np.sin(F)-C*dw*s2,
           'w eq': d(P['dw'])+2/rr*dw-M*M*w-C*dF*s2}
    if 's' in P:
        out['s eq'] = -d(P['ds'])+(2/rr**2+M*M)*P['s'][j]+C*dF*s2*rr**2
    k = rr > 0.05
    return {a: '%.1e (r>0.05), %.1e (all)' % (np.abs(v[k]).max(), np.abs(v).max()) for a, v in out.items()}


def main():
    results, profiles, diag = {}, {}, {}
    for name, m in SETS.items():
        print('set', name, flush=True)
        g = first_guess(m, C)
        if g is None:
            raise SystemExit('no starting solution for '+name)
        sols = {}
        for n, R in [(n, BOXES[-1]) for n in MESHES]+[(MESHES[-1], R) for R in BOXES[:-1]]:
            o = solve(m, n, R, g)
            if o is None:
                raise SystemExit('solve failed')
            sols[n, R] = o, evaluate(name, m, o)

        def lev(n, R):
            return dict(label='n=%d, R=%g' % (n, R), **{k: st(sols[n, R][1][k]) for k in LK[name]})
        o, last = sols[MESHES[-1], BOXES[-1]]
        results[name] = {k: st(last[k]) for k in KEYS[name]}
        results[name]['meshes'] = [lev(n, BOXES[-1]) for n in MESHES]
        results[name]['boxes'] = [lev(MESHES[-1], R) for R in BOXES]
        r = 20*(np.arange(4001)/4000)**2
        P = dict(zip(['F', 'dF', 'w', 'dw', 's', 'ds'], fields(o, r)))
        if name == 'B':
            del P['s'], P['ds']
        profiles[name] = {k: [st(float(x)) for x in v] for k, v in P.items()}
        diag[name] = dict(tests=tests(last), residuals=residual_check(m, P), levels={
            'n=%d, R=%g' % k: s[1] for k, s in sols.items()})
    print('control', flush=True)
    g = first_guess(1., 0.9*C)
    o = solve(1., MESHES[-1], BOXES[-1], g, 0.9*C) if g is not None else None
    if o is not None:
        res = evaluate('control', 1., o); t = tests(res)
        bad = [k for k, v in t.items() if abs(v) > BROKEN]
        results['control'] = {k: st(res[k]) for k in KEYS['control']}
        results['control']['verdict'] = (
            ('broken: failed '+', '.join(bad) if bad else 'not detected') +
            '; (T1+3T2-T3-3T4)/T1 = %.12e, (T5-2(T3+T4))/T5 = %.3e, N-1 = %.3e'
            % (t['virial'], t['w'], t['N']))
        diag['control'] = dict(tests=t, V=t['virial']*res['T1'], V_predicted=-(res['T3']+3*res['T4'])/10)
    else:
        results['control'] = {k: 'nan' for k in KEYS['control']}
        results['control']['verdict'] = 'did not converge'
    for fn, ob in (('results.json', results), ('profiles.json', profiles), ('diagnostics.json', diag)):
        with open(fn, 'w') as fh:
            json.dump(ob, fh, indent=1)


if __name__ == '__main__':
    main()
