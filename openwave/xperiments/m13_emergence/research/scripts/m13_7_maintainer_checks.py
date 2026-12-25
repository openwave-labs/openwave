"""M13.7 maintainer side checks, written by an AI agent: numbers of the maintainers' review that do not come from the raw records.

  tower   the Dirichlet levels of -(a^2 psi')' = lambda psi on [-S, S] with a = cosh^(2/5)(5 s/2): the first level and the
          mass ratios of the next two, to set the gap of B2 beside the tower of the canonical page (1.6802, 2.3811)
  tone    the signal-to-noise ratio that the plan's estimator returns for one pure tone at the massive levels of A2, over
          361 phases, with two paddings of the record
  loop    arithmetic only: the one-loop size of 1/e^2 from Weyl fermions with the charges 1, 5, -7, -8, 9
  dipole  the massless mode of the plan's dipole pulse on the periodic box L = 14, exact in time (closed form) and with the
          exact symbol of each derivative: spectral on 96^3 and 128^3 (the continuum reference), D4 on the grids of R1 and
          R2, D6 on the grid of the audit. This is the code of the review of the plan (pull request #840), whose table of
          predicted errors was posted before the runs. It takes a few minutes.

Reads no file and writes none. Run: python3 m13_7_maintainer_checks.py [tower] [tone] [loop] [dipole]   (default: the first three)
"""
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.signal.windows import tukey


def tower():
    S = 0.4*np.arcsinh(np.sqrt(1e5 - 1))

    def levels(n, k=4):
        ds = 2*S/n
        s = -S + ds*np.arange(n + 1)
        a2 = np.cosh(2.5*(s[:-1] + ds/2))**0.8
        return eigh_tridiagonal((a2[:-1] + a2[1:])/ds**2, -a2[1:-1]/ds**2, select="i", select_range=(0, k - 1))[0]
    l2, l3 = levels(4000), levels(8000)
    ext = l3 + (l3 - l2)/3
    print("tower: S =", round(S, 6), "| levels:", np.round(ext, 5), "| mass ratios to the first:", np.round(np.sqrt(ext/ext[0]), 5),
          "| second level at k = 0: omega =", round(float(np.sqrt(ext[1])), 3))


def tone():
    dt = 0.05
    t = np.arange(1.0, 24.0 + 1e-9, dt)
    w = tukey(len(t), 0.2)
    for name, nfft in (("padding 8 x record", 8*len(t)), ("padding 8 x next power of two", 8*int(2**np.ceil(np.log2(len(t)))))):
        om = 2*np.pi*np.fft.rfftfreq(nfft, dt)
        m = (om >= 0.1) & (om <= 3.0)
        for label, f in (("face level 0.551766", 0.551766), ("bulk level 0.859149", 0.859149)):
            v = []
            for ph in np.linspace(0, 2*np.pi, 361):
                P = np.abs(np.fft.rfft(np.cos(f*t + ph)*w, nfft))**2
                v.append(P[m].max()/np.median(P[m]))
            print(f"tone: {name}, {label}: SNR between {min(v):.0f} and {max(v):.0f} over 361 phases")


def loop():
    q = np.array([1, 5, -7, -8, 9])
    c = (q**2).sum()/(24*np.pi**2)
    print("loop: sum q =", q.sum(), "| sum q^3 =", (q**3).sum(), "| sum q^2 =", (q**2).sum(), "| 1/e^2 per unit of ln(L^2/mu^2):", round(c, 4))
    print("loop: ratio of scales needed for 10.8107:", round(float(np.exp(0.5*10.8107/c)), 1),
          "| 1/e^2 at a ratio of 10:", round(float(c*np.log(100.0)), 2), "=", round(float(100*c*np.log(100.0)/10.8107), 1), "% of 10.8107")


# ---- the dipole solution (the code of the review of the plan, unchanged)
L = 14.0; SIG = 0.40
def chi(u):
    s = np.clip((u-1.05)/0.35, 0, 1); return 1-10*s**3+15*s**4-6*s**5
OMS = np.array([2*np.pi, 4*np.pi]); CS = np.array([np.pi, -np.pi/2])      # f'(t) = sum CS*sin(OMS t) on (0,1)
f = lambda t: np.where((t > 0) & (t < 1), np.sin(np.pi*t)**4, 0.0)
def duhamel(om, t):
    """C = int_0^min(t,1) cos(om (t-t')) f'(t') dt',  Sn = int sin(om (t-t')) f'(t') dt' / om ; om>0 array, t scalar"""
    tau = min(t, 1.0); C = np.zeros_like(om); Sn = np.zeros_like(om)
    if tau <= 0: return C, Sn
    for O, c in zip(OMS, CS):
        dm = O-om; dp = O+om
        dm = np.where(np.abs(dm) < 1e-9, 1e-9, dm)
        # cos(om(t-t')) sin(O t') = 1/2 [ sin(dm t' + om t) + sin(dp t' - om t) ]
        C += c*0.5*((-np.cos(dm*tau+om*t)+np.cos(om*t))/dm + (-np.cos(dp*tau-om*t)+np.cos(-om*t))/dp)
        # sin(om(t-t')) sin(O t') = 1/2 [ cos(dp t' - om t) - cos(dm t' + om t) ]
        Sn += c*0.5*((np.sin(dp*tau-om*t)-np.sin(-om*t))/dp - (np.sin(dm*tau+om*t)-np.sin(om*t))/dm)
    return C, Sn/om
def traces(N, scheme, times, recv=(1.75, 3.50)):
    h = L/N; x = (np.arange(N)-N//2)*h; X,Y,Z = np.meshgrid(x,x,x,indexing="ij"); r = np.sqrt(X*X+Y*Y+Z*Z)
    g = np.exp(-r*r/(2*SIG**2))*chi(r)
    G = np.fft.fftn(np.fft.ifftshift(g))/N**3                      # origin at index 0 after the shift: real, even
    k1 = 2*np.pi*np.fft.fftfreq(N, h)
    if scheme == "d4": d1 = np.sin(k1*h)*(4-np.cos(k1*h))/(3*h)
    elif scheme == "d6": d1 = (1.5*np.sin(k1*h)-0.3*np.sin(2*k1*h)+np.sin(3*k1*h)/30)/h
    else:
        d1 = k1.copy(); d1[N//2] = 0.0                              # spectral: the unpaired Nyquist mode carries no derivative
    DX,DY,DZ = np.meshgrid(d1,d1,d1,indexing="ij"); KX = np.meshgrid(k1,k1,k1,indexing="ij")[0]
    om = np.sqrt(DX**2+DY**2+DZ**2).ravel(); G = G.ravel().real; dx = DX.ravel(); dy = DY.ravel(); kx = KX.ravel()
    keep = np.abs(G) > 1e-14*np.abs(G).max(); om, G, dx, dy, kx = om[keep], G[keep], dx[keep], dy[keep], kx[keep]
    z = om < 1e-12; omz = np.where(z, 1.0, om)
    yT = np.where(z, 0.0, 1-dy*dy/omz**2)                           # y-component of the transverse part of y-hat
    yL = 1-yT
    ph = [np.exp(1j*kx*rr) for rr in recv]
    Ey = np.zeros((len(recv), len(times))); Bz = np.zeros_like(Ey)
    for j, t in enumerate(times):
        C, Sn = duhamel(omz, t)
        ey = -G*(yT*C + yL*f(t))                                    # E = -dA/dt ; longitudinal part is -P_L
        bz = 1j*dx*G*yT*Sn                                          # B_z = i (d_x a_y - d_y a_x), a = G*Sn*(yhat - dhat dhat_y)
        bz = 1j*G*Sn*(dx*yT - dy*(-dx*dy/omz**2))                   # a_x = -G Sn dx dy/om^2
        bz = np.where(z, 0.0, bz)
        for i in range(len(recv)):
            Ey[i, j] = np.sum(ey*ph[i]).real; Bz[i, j] = np.sum(bz*ph[i]).real
    return Ey, Bz
def observables(times, Ey, Bz):
    out = {}
    for i, (lo, hi) in enumerate(((1.0, 4.5), (2.5, 6.2))):
        m = (times >= lo-1e-9) & (times <= hi+1e-9)
        out[f"Z{i+1}"] = np.sqrt(np.mean(Ey[i, m]**2)/np.mean(Bz[i, m]**2))
        tt = times[m]; a = np.abs(Ey[i, m]); p = np.argmax(a); out[f"tpk{i+1}"] = tt[p]
        if 0 < p < len(a)-1:
            y0, y1, y2 = a[p-1], a[p], a[p+1]; out[f"tpi{i+1}"] = tt[p] + 0.5*(y0-y2)/(y0-2*y1+y2)*(tt[1]-tt[0])
        else: out[f"tpi{i+1}"] = tt[p]
        out[f"S{i+1}"] = np.sign(Ey[i, m][p]*Bz[i, m][p])
    out["dt"] = out["tpk2"]-out["tpk1"]; out["dti"] = out["tpi2"]-out["tpi1"]
    return out


def dipole():
    times = np.round(np.arange(0, 7.0001, 0.02), 6)
    res = {}
    for tag, N, sch in (("spectral 96", 96, "sp"), ("spectral 128", 128, "sp"), ("R1, 48, D4", 48, "d4"), ("R2, 64, D4", 64, "d4"), ("audit, 48, D6", 48, "d6")):
        res[tag] = observables(times, *traces(N, sch, times))
        o = res[tag]
        print(f"dipole: {tag:14s} E/B at r1 {o['Z1']:.7f}  at r2 {o['Z2']:.7f}  peak delay {o['dti']:.7f}", flush=True)
    ref = res["spectral 128"]
    for tag in ("R1, 48, D4", "R2, 64, D4", "audit, 48, D6"):
        o = res[tag]
        print(f"dipole: {tag:14s} against spectral 128: E/B {100*(o['Z1']/ref['Z1'] - 1):+.2f}% {100*(o['Z2']/ref['Z2'] - 1):+.2f}%  delay {100*(o['dti']/ref['dti'] - 1):+.2f}%")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["tower", "tone", "loop"]
    for name in parts:
        {"tower": tower, "tone": tone, "loop": loop, "dipole": dipole}[name]()
