# Whole computation. Run: ./py solve.py   (writes results.json, profiles.json, levels.txt)
#
# Regular variables on [0, R]:
#   F = pi*G(r) + r*p,  G = exp(-r^2);   P = F';   w, v = w';
#   set A: s = r^2*a, s' = r*b;          set B: (-lap + M^2) u = w, q = u' (cross-check of K only)
# All are finite at r = 0 and keep relative accuracy where F is tiny.
import json
import numpy as np
from scipy.integrate import solve_bvp

# ---------------- fixed settings ----------------
Gc = 15.0
MM = 3.0                 # M^2
M = np.sqrt(MM)
C0 = Gc/(2*np.pi**2)
BOXES = [12.0, 18.0, 24.0, 36.0]
TOL_ADAPT = 1e-5         # adaptive base mesh
TOL_FIXED = 1e-8         # Newton tolerance on the bisected meshes (no node is added there)
NPOLISH = 4              # solves per fixed mesh, each restarted from the previous one
NBISECT = 4              # mesh levels: base bisected 1..NBISECT times
QMAX, NPAN, NGL = 60.0, 60, 10      # Fourier grid for K
NTH, NPH = 24, 16                   # angular grid for K
TSTEPS = [0.02, 0.04, 0.08]         # steps for K; the middle one is reported
THRESH = 1e-6            # broken-solver threshold, see REPORT.md

# ---------------- outer behaviour of F for m = 0: F = sum g_k u^k, u = A/r^2 ----------------
KMAX = 11


def outer_series():
    # (4k^2 - 2k) g_k = [sin 2F]_k, odd k, g_1 = 1
    g = np.zeros(KMAX+1)
    g[1] = 1.0
    for k in range(3, KMAX+1, 2):
        x = 2*g
        x2 = np.convolve(x, x)[:KMAX+1]
        term, tot = x.copy(), np.zeros(KMAX+1)
        for j in range(1, KMAX//2+1):
            term = -np.convolve(term, x2)[:KMAX+1]/((2*j)*(2*j+1))
            tot += term
        g[k] = tot[k]/(4*k*k - 2*k - 2)
    return g


GS = outer_series()
KS = np.arange(KMAX+1)


def Gu(u):
    return np.polyval(GS[::-1], u)


def uGu(u):
    return np.polyval((KS*GS)[::-1], u)


def invG(F):
    u = F
    for _ in range(30):
        u = u - (Gu(u) - F)*u/uGu(u) if u != 0 else 0.0
    return u


# ---------------- equations ----------------
def Fof(r, p):
    return np.pi*np.exp(-r*r) + r*p


def sinF_over_r(r, p):
    rr = np.where(r > 0, r, 1.0)
    d = r*p + np.pi*np.expm1(-r*r)               # F - pi
    return np.where(r > 0, np.where(r < 1, -np.sin(d), np.sin(Fof(r, p)))/rr, -p)


def sin_minus(x):                                 # sin(x) - x without cancellation
    x2 = x*x
    ser = -x*x2/6*(1 - x2/20*(1 - x2/42*(1 - x2/72*(1 - x2/110*(1 - x2/156)))))
    return np.where(np.abs(x) < 0.5, ser, np.sin(x) - x)


def bracket(r, p):                                # sin(2F)/r^2 - 2p/r
    rr = np.where(r > 0, r, 1.0)
    e = np.pi*np.expm1(-r*r)
    small = (sin_minus(2*(r*p + e)) + 2*e)/rr**2
    large = (np.sin(2*Fof(r, p)) - 2*r*p)/rr**2
    return np.where(r > 0, np.where(r < 1, small, large), -2*np.pi)


def make(setname, cF, c):
    mm = 1.0 if setname == 'A' else 0.0
    S = np.zeros((6, 6))
    S[0, 0], S[0, 1] = -1, 1
    S[1, 0], S[1, 1] = 2, -2
    S[3, 3] = -2
    if setname == 'A':
        S[4, 4], S[4, 5], S[5, 4], S[5, 5] = -2, 1, 2, -1
    else:
        S[5, 5] = -2

    def fun(r, y):
        p, P, w, v, a, b = y
        sr2 = sinF_over_r(r, p)**2
        f = np.empty_like(y)
        f[0] = 2*np.pi*np.exp(-r*r)
        f[1] = bracket(r, p) + mm*np.sin(Fof(r, p)) + cF*v*sr2
        f[2] = v
        f[3] = MM*w + c*P*sr2
        if setname == 'A':
            f[4] = 0
            f[5] = MM*r*a + c*P*sr2*r
        else:
            f[4] = b
            f[5] = MM*a - w
        return f

    def bc(ya, yb, R):
        F = Fof(R, yb[0])
        out = [ya[0] - ya[1], ya[3]]
        if setname == 'A':
            out.append(2*ya[4] - ya[5])
            out.append(yb[1] + F*(1 + (R+2)/(R*(R+1))))            # F ~ e^-r (1/r + 1/r^2)
            out.append(yb[3] + (M + 1/R)*yb[2])                    # w ~ e^-Mr / r
            out.append(R*yb[5] + R*R*yb[4]*(M + 1/(M*R*R + R)))    # s ~ e^-Mr (1 + 1/(M r))
        else:
            u = invG(F)
            out.append(ya[5])
            out.append(yb[1] + 2/R*uGu(u))                         # F = u - u^3/21 + ...
            # w, u: forced power-law part + free Yukawa part
            s9 = 2*c*(u*R*R)**3
            wp = s9*(R**-9/MM + 72*R**-11/MM**2 + 7920*R**-13/MM**3)
            dwp = -s9*(9*R**-10/MM + 792*R**-12/MM**2 + 13*7920*R**-14/MM**3)
            up = s9*(R**-9/MM**2 + 2*72*R**-11/MM**3 + 3*7920*R**-13/MM**4)
            dup = -s9*(9*R**-10/MM**2 + 2*792*R**-12/MM**3 + 39*7920*R**-14/MM**4)
            h, dh = yb[2] - wp, yb[3] - dwp
            out.append(dh + (M + 1/R)*h)
            # (-lap+M^2) u = w: the free part is h_u e^-Mr/r plus r-linear response to h
            k, dk = yb[4] - up, yb[5] - dup
            out.append(dk + (M + 1/R)*k - h/(2*M))
        return np.array(out)
    return fun, bc, S


def base_mesh():
    return np.concatenate([np.linspace(0, 3, 61)[:-1], np.linspace(3, 12, 61)[:-1],
                           np.linspace(12, 36, 61)])


def guess(r, c):
    d = np.sqrt(r*r + 1)
    F, P = np.pi*(1 - r/d), -np.pi/d**3
    rr = np.where(r > 0, r, 1)
    p = np.where(r > 0, (F - np.pi*np.exp(-r*r))/rr, -np.pi)
    y = np.zeros((6, r.size))
    y[0], y[1] = p, P
    y[2] = 0.5*c*np.exp(-r*r/2)*np.pi
    y[3] = -r*y[2]
    return y


def fixed_solve(sysm, x, y):
    fun, bc, S = sysm
    R = x[-1]
    change = np.nan
    for _ in range(NPOLISH):
        sol = solve_bvp(fun, lambda ya, yb: bc(ya, yb, R), x, y, S=S, tol=TOL_FIXED, max_nodes=x.size)
        if sol.x.size != x.size or sol.status == 2:
            raise RuntimeError('fixed-mesh solve failed: ' + sol.message)
        change = np.max(np.abs(sol.y - y))
        y = sol.y
    return sol, change


# ---------------- functionals ----------------
XG, WG = np.polynomial.legendre.leggauss(6)
XT, WT = np.polynomial.legendre.leggauss(60)


def functionals(setname, sol, c):
    x = sol.x
    R = x[-1]
    hh = np.diff(x)/2
    r = (x[:-1] + hh)[:, None] + hh[:, None]*XG
    W = (hh[:, None]*WG).ravel()
    r = r.ravel()
    p, P, w, v, a, b = sol.sol(r)
    F = Fof(r, p)
    sF2 = (r*sinF_over_r(r, p))**2
    mm = 1.0 if setname == 'A' else 0.0

    def I(f):
        return float(np.sum(W*f))
    o = {}
    o['T1'] = 2*np.pi*I(r*r*P*P + 2*sF2)
    o['T2'] = 4*np.pi*mm*I(r*r*2*np.sin(F/2)**2)
    o['T3'] = 2*np.pi*I(r*r*v*v)
    o['T4'] = 2*np.pi*MM*I(r*r*w*w)
    o['T5'] = -4*np.pi*c*I(w*P*sF2)
    o['N'] = -2/np.pi*I(P*sF2)
    if setname == 'A':
        o['I_a'] = 8*np.pi/3*I(r*r*sF2)
        o['I_b'] = 8*np.pi/3*I(r*r*b*b + 2*r*r*a*a + MM*r**4*a*a)
        o['I_b_src'] = -8*np.pi/3*c*I(r*r*a*P*sF2)     # same integral through the equation for s
    box = dict(o)

    # part outside the box, from the values at its edge
    pe, Pe, we, ve, ae, be = sol.y[:, -1]
    Fe = Fof(R, pe)
    o['N'] += 2/np.pi*(-sin_minus(2*Fe)/4)              # exact: (2/pi)(F/2 - sin(2F)/4)
    if setname == 'A':
        t = R + 20*(XT + 1)
        wt = 20*WT
        k = np.exp(-(t-R))*(1/t + 1/t**2)/(1/R + 1/R**2)
        Ft, dFt = Fe*k, -Fe*k*(1 + (t+2)/(t*(t+1)))
        o['T1'] += 2*np.pi*np.sum(wt*(t*t*dFt**2 + 2*np.sin(Ft)**2))
        o['T2'] += 4*np.pi*np.sum(wt*t*t*2*np.sin(Ft/2)**2)
        o['I_a'] += 8*np.pi/3*np.sum(wt*t*t*np.sin(Ft)**2)
        t4 = np.pi*M*we**2*R**2
        o['T4'] += t4
        o['T3'] += 2*np.pi*R*R*we**2*(M + 1/R) - t4
        o['I_b'] += -8*np.pi/3*(R*R*ae)*(R*be)
        A = 0.0
    else:
        ue = invG(Fe)
        A = ue*R*R
        z = (XT + 1)/2                                   # z = R/r
        wt = WT/2*R/z**2
        o['T1'] += 2*np.pi*np.sum(wt*(4*uGu(ue*z*z)**2 + 2*np.sin(Gu(ue*z*z))**2))
        t4, t3 = 2*np.pi*MM*we**2*R**3/15, 2*np.pi*81*we**2*R/17     # w ~ r^-9
        o['T4'] += t4
        o['T3'] += t3
        o['T5'] += 2*(t3 + t4)
    o['E'] = o['T1'] + o['T2'] - o['T3'] - o['T4'] + o['T5']
    o['A'] = A
    o['R1'] = (o['T5'] - 2*(o['T3'] + o['T4']))/o['T5']
    o['R2'] = (o['T1'] + 3*o['T2'] - o['T3'] - 3*o['T4'])/o['T1']

    if setname == 'B':
        # route 2 for K, real space: second-order response of w (l = 0 and 2 parts included)
        gn = -c*P*sF2/r**2
        o['K_real'] = 8/3*o['T1'] - 8/3*o['T3'] \
            + 16/15*4*np.pi*I(r*r*(MM*w - gn)*(MM*a - w))
        K_route1(o, r, W, P, sF2)
    return o, box


def K_route1(o, r, W, P, sF2):
    # E(t) for the carried field. w is solved again exactly in Fourier space:
    # n_t^(k) = n^(|A k|), w_t^ = g n_t^/(k^2+M^2); integrate over q = A k.
    ed = np.linspace(0, QMAX, NPAN+1)
    xq, wq = np.polynomial.legendre.leggauss(NGL)
    hq = QMAX/NPAN/2
    q = (ed[:-1, None] + hq + hq*xq).ravel()
    wq = np.tile(hq*wq, NPAN)
    dens = -2/np.pi*W*P*sF2
    nq = np.array([np.sum(dens*np.sinc(qq*r/np.pi)) for qq in q])
    o['nq_end'] = abs(nq[-1])
    ct, wct = np.polynomial.legendre.leggauss(NTH)
    ph = (np.arange(NPH) + 0.5)*2*np.pi/NPH
    sx = ((1-ct**2)[:, None]*np.cos(ph)**2).ravel()
    sy = ((1-ct**2)[:, None]*np.sin(ph)**2).ravel()
    sz = np.repeat(ct**2, NPH)
    wa = np.repeat(wct/2/NPH, NPH)

    def Et(t):
        k2 = q[:, None]**2*(np.exp(-2*t)*sx + np.exp(2*t)*sy + sz)
        D = 1/(k2 + MM)
        pre = Gc**2*4*np.pi*wq*q*q*nq**2/(2*np.pi)**3
        t5 = np.sum(pre*(D@wa))
        t3 = 0.5*np.sum(pre*((k2*D*D)@wa))
        t4 = 0.5*MM*np.sum(pre*((D*D)@wa))
        t1 = o['T1']/3*(np.exp(2*t) + np.exp(-2*t) + 1)
        return t1 - t3 - t4 + t5
    o['E_fourier'] = Et(0.0)
    o['K_steps'] = []
    for h in TSTEPS:
        e = [Et(j*h) for j in range(-3, 4)]
        cf = [1/90, -3/20, 3/2, -49/18, 3/2, -3/20, 1/90]
        o['K_steps'].append(float(np.dot(cf, e))/h**2)
    o['K'] = o['K_steps'][1]


# ---------------- driver ----------------
LOG = open('levels.txt', 'w')


def log(*a):
    s = ' '.join(str(v) for v in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def show(label, o, box, change):
    log('  [%s] last polish change %.1e' % (label, change))
    for k in ('E', 'T1', 'T2', 'T3', 'T4', 'T5', 'N', 'I_a', 'I_b', 'I_b_src', 'K', 'K_real', 'E_fourier'):
        if k in o:
            log('     %-9s %.13f' % (k, o[k]) + ('   box only %.13f' % box[k] if k in box else ''))
    log('     R1 %.2e  R2 %.2e  A %.10f' % (o['R1'], o['R2'], o['A']))
    if 'K_steps' in o:
        log('     K by step', TSTEPS, ['%.10f' % v for v in o['K_steps']], 'n^(QMAX) %.1e' % o['nq_end'])


def bisect(x):
    z = np.empty(2*x.size - 1)
    z[::2], z[1::2] = x, (x[1:] + x[:-1])/2
    return z


def dec(v):
    return '%.17g' % v if np.isfinite(v) else 'nan'


def level(setname, label, o):
    d = {'label': label}
    for k in ('E', 'T1', 'N') + (('I_a', 'I_b') if setname == 'A' else ('K',)):
        d[k] = '%.14f' % o[k]
    return d


def adaptive(setname, cF, c):
    fun, bc, S = make(setname, cF, c)
    x = base_mesh()
    sol = solve_bvp(fun, lambda ya, yb: bc(ya, yb, x[-1]), x, guess(x, c), S=S, tol=TOL_ADAPT, max_nodes=20000)
    log(' adaptive base:', sol.message, 'nodes', sol.x.size)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return (fun, bc, S), sol


def residuals(setname, sol, c):
    r = np.linspace(0, 1, 4001)**2*20
    r = r[r > 1e-2]
    y, dy = sol.sol(r), sol.sol(r, 1)
    F, s2 = Fof(r, y[0]), np.sin(Fof(r, y[0]))**2/r**2
    mm = 1.0 if setname == 'A' else 0.0
    e1 = dy[1] + 2/r*y[1] - np.sin(2*F)/r**2 - mm*np.sin(F) - c*y[3]*s2
    e2 = dy[3] + 2/r*y[3] - MM*y[2] - c*y[1]*s2
    log('  printed equations at the saved points (r > 0.01), max |residual|: F %.1e  w %.1e'
        % (np.abs(e1).max(), np.abs(e2).max()))
    log('  F falls steadily at the saved points:', bool(np.all(np.diff(F) < 0)))


def run(setname):
    log('SET', setname)
    sysm, sol = adaptive(setname, C0, C0)
    meshes = []
    for i in range(1, NBISECT+1):
        x = bisect(sol.x)
        sol, ch = fixed_solve(sysm, x, sol.sol(x))
        o, box = functionals(setname, sol, C0)
        lab = '%d nodes, box r=%g' % (x.size, x[-1])
        show('mesh ' + lab, o, box, ch)
        meshes.append(level(setname, lab, o))
    boxes = []
    for R in BOXES[:-1]:
        x = sol.x[sol.x <= R*(1 + 1e-14)]
        assert abs(x[-1] - R) < 1e-12
        sb, ch = fixed_solve(sysm, x, sol.sol(x))
        ob, box = functionals(setname, sb, C0)
        lab = 'box r=%g, %d nodes' % (R, x.size)
        show(lab, ob, box, ch)
        boxes.append(level(setname, lab, ob))
    boxes.append(level(setname, 'box r=%g, %d nodes' % (sol.x[-1], sol.x.size), o))
    residuals(setname, sol, C0)
    keys = ['E', 'T1', 'T2', 'T3', 'T4', 'T5', 'N'] + (['I_a', 'I_b'] if setname == 'A' else ['K'])
    res = {k: '%.14f' % o[k] for k in keys}
    res['meshes'], res['boxes'] = meshes, boxes
    r = 20*(np.arange(4001)/4000)**2
    y = sol.sol(r)
    pr = {'F': Fof(r, y[0]), 'dF': y[1], 'w': y[2], 'dw': y[3]}
    if setname == 'A':
        pr['s'], pr['ds'] = r*r*y[4], r*y[5]
    return res, {k: [dec(v) for v in f] for k, f in pr.items()}


def broken(o):
    return abs(o['R2']) > THRESH or abs(o['R1']) > THRESH or abs(o['N'] - 1) > THRESH


def control():
    log('CONTROL (set A, c -> 0.9 c in the F equation only)')
    keys = ['E', 'T1', 'T2', 'T3', 'T4', 'T5', 'N']
    try:
        sysm, sol = adaptive('A', 0.9*C0, C0)
        for i in range(NBISECT):
            x = bisect(sol.x)
            sol, ch = fixed_solve(sysm, x, sol.sol(x))
        o, box = functionals('A', sol, C0)
    except RuntimeError as e:
        return dict({k: 'nan' for k in keys}, verdict='did not converge: ' + str(e))
    show('control %d nodes' % x.size, o, box, ch)
    pred = -0.1*(o['T3'] + 3*o['T4'])/o['T1']
    log('     R2 predicted for this defect %.10f, found %.10f' % (pred, o['R2']))
    res = {k: '%.14f' % o[k] for k in keys}
    res['verdict'] = ('%s: (T1+3*T2-T3-3*T4)/T1 = %.6e (threshold %.0e); T5=2(T3+T4) holds to %.1e and N=1 to %.1e, '
                      'neither of which can see this defect'
                      % ('broken, detected' if broken(o) else 'NOT detected', o['R2'], THRESH, abs(o['R1']), abs(o['N']-1)))
    log('     verdict:', res['verdict'])
    return res


if __name__ == '__main__':
    ra, pa = run('A')
    rb, pb = run('B')
    rc = control()
    json.dump({'A': ra, 'B': rb, 'control': rc}, open('results.json', 'w'), indent=1)
    json.dump({'A': pa, 'B': pb}, open('profiles.json', 'w'))
    log('done')
