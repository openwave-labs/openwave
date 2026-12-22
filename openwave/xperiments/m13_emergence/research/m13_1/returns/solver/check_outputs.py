# checks results.json / profiles.json from the files alone
import json
import sys
import numpy as np
res, pro = json.load(open('results.json')), json.load(open('profiles.json'))
lev = {'A': ['label', 'E', 'T1', 'N', 'I_a', 'I_b'], 'B': ['label', 'E', 'T1', 'N', 'K']}
for k in 'AB':
    for q in ('meshes', 'boxes'):
        assert all(list(d) == lev[k] for d in res[k][q])
        assert all(res[k][q][-1][n] == res[k][n] for n in lev[k][1:])
    print(k, {n: v for n, v in res[k].items() if isinstance(v, str)})
print('control', res['control'])

j = np.arange(4001)
r, rj = 20*(j/4000)**2, 40*j/4000**2
c, M2 = 15/(2*np.pi**2), 3.0


def D(f):    # 6th-order central difference in j, then chain rule; points 3..3997
    d = sum(a*(np.roll(f, -k) - np.roll(f, k)) for k, a in ((1, 3/4), (2, -3/20), (3, 1/60)))
    return (d[3:-3]/rj[3:-3])


t = slice(3, -3)
for k, m in (('A', 1), ('B', 0)):
    p = {n: np.array([float(v) for v in f]) for n, f in pro[k].items()}
    assert all(len(f) == 4001 and np.all(np.isfinite(f)) for f in p.values())
    F, P, w, v, R = p['F'][t], p['dF'][t], p['w'][t], p['dw'][t], r[t]
    s2 = np.sin(F)**2/R**2
    out = {'dF': D(p['F']) - P, 'dw': D(p['w']) - v,
           'eqF': D(p['dF']) + 2/R*P - np.sin(2*F)/R**2 - m*np.sin(F) - c*v*s2,
           'eqw': D(p['dw']) + 2/R*v - M2*w - c*P*s2}
    if k == 'A':
        out['ds'] = D(p['s']) - p['ds'][t]
        out['eqs'] = D(p['ds']) - (2/R**2 + M2)*p['s'][t] - c*P*s2*R**2
    print(k, 'max |residual| for r > 0.05:', {n: '%.1e' % np.abs(e[R > 0.05]).max() for n, e in out.items()})
    print('   F(0) %.15g  F(20) %.6e  w(0) %.12g  max diff F %.1e' % (p['F'][0], p['F'][-1], p['w'][0], np.diff(p['F']).max()))
if len(sys.argv) > 1:
    print('files loaded:', sorted({m.__name__.split('.')[0] for m in list(sys.modules.values())}))
