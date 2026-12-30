"""M12.2, one sealed result. Offline. Usage: python3 -IB reproduce.py work/m12-primary
Recompute state, stage, return, B and BS peaks, then reduce the authenticated
summaries under §§5–7. Other observables and receipts come from the sealed
reader. No solver, code from the evidence directory or network is invoked.
"""
import hashlib
import math
import json
from pathlib import Path
import sys
import numpy as np

HAND = '1f9bdaf18406224748071138f94a84106d29ced4ed63f31711ad8fc2b7fe7bf3'
REVIEW = '0f5084bc8828a19b28b6d56c8eae047891a81915398985a019252c43091c518a'
CODE = '5389b8af43bfd014cf79e4684c3630b62d93ecaf8551b9068ee8810278b35c3c'
MERGE = '5e5c23d4d697e767cf010f5477dbec1f5c84fae6'
ORDER = ['PASS', 'INCONCLUSIVE', 'FAIL', 'INVALID']
LIMITS = dict(first=3e-12, stages=3e-12, b1=3e-12, b2=3e-12, reverse=3e-12,
              track=3e-11, gauge=2e-11, gauss=2e-11, norm=1e-11)


def require(b, why):
    if not b:
        raise ValueError(why)


def checked(path, expected):
    require(path.is_file() and not path.is_symlink(), 'missing evidence ' + path.name)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, 'hash mismatch ' + path.name)
    return raw


def ratio(x, y):
    # §7 covers breakdown even when both inputs are finite. The archived
    # scalar helper and full implementation diverge on a synthetic overflow.
    if not all(type(v) in (float, int) and 0 <= v <= sys.float_info.max and
               math.isfinite(v) for v in (x, y)):
        return 'INVALID'
    if y <= 1e-11:
        return 'INCONCLUSIVE' if x <= 4.5e-11 else 'FAIL'
    r = x/y
    if not math.isfinite(r):
        return 'INVALID'
    return 'PASS' if 3.5 <= r <= 4.5 else 'FAIL'


def decide(row):
    # The two fixed digests above enforce the original complete schemas.
    e, f, L = (row[k] for k in ('eligibility', 'faults', 'levels'))
    low = dict(H0=0, N0=0, amplitude=.01, gauge_gradient=.001, flux=.001,
               force=.001, p_shift=1e-6, axis_kick=1e-6, matter_change=1e-6)
    high = dict(gauss0=2e-13, reference_gap=3e-13, reference_gauss=2e-11, reference_norm=1e-11)
    bs = f['BS']
    small = dict(B=1e-6, X=1e-7, Y=1e-7, Z=1e-7, P=1e-7, S2=1e-8)
    valid = [len(row['receipts']) == 22, all(v is True for v in row['receipts'].values()),
             all(e[k] > low[k] for k in low), all(e[k] < high[k] for k in high),
             all(f[k]['gap'] > small[k] for k in small),
             all(f[k]['residual'] < 3e-11 for k in 'BXYZ'),
             all(bs[i+'_gap'] > 1e-7 and bs[i+'_residual'] < 3e-11 for i in ('b1', 'b2')),
             bs['endpoint'] < 3e-12, L['6']['first'] >= 3e-12 or bs['reference'] < 3e-12]
    for m, level in L.items():
        valid += [level['gauge0'] < 2e-11, all(n == int(m)+1 for n in level['snapshots'].values())]
    gates = all(a[k] < bound for a in L.values() for k, bound in LIMITS.items())
    x, y, z = [L[str(i)]['energy'] for i in (6, 12, 24)]
    d = row['state_diff']
    votes = [ratio(x, y), ratio(y, z), ratio(d['6'], d['12'])]
    return max(votes + ['PASS' if gates else 'FAIL', 'PASS' if all(valid) else 'INVALID'], key=ORDER.index)


def peak(a):
    return float(np.abs(a).max())


def distance(a, b, sa, sb, prefix='', other=''):
    return max(peak(a[prefix+k][sa] - b[other+k][sb]) for k in ('z', 'A', 'E'))


def compute(root):
    rec, rev = root/'record', root/'analysis'
    hand = json.loads(checked(rec/'handoff.json', HAND))
    report = json.loads(checked(rev/'analysis.json', REVIEW))
    require((root/'OPENWAVE_COMMIT').read_text() == MERGE+'\n', 'registration')
    require(report['handoff_sha256'] == HAND and
            hand['source_manifest_sha256'] == report['source_manifest_sha256'] == CODE, 'handoff')
    checked(root/'CODE.sha256', CODE)
    for name, digest in report['assets'].items():
        checked(rev/name, digest)
    for family, digest in hand['seals'].items():
        manifest = json.loads(checked(rec/(family+'.json'), digest))
        for name, file_hash in manifest['assets'].items():
            checked(rec/'raw'/family/name, file_hash)
    original = json.loads((rev/'verdict.json').read_bytes())
    out = {}
    for case in ('C4', 'C5'):
        row = json.loads((rev/(case+'_summary.json')).read_bytes())
        def arrays(family, key):
            with np.load(rec/'raw'/family/case/(key+'.npz'), allow_pickle=False) as data:
                return dict(data)
        levels = {}
        for m in (6, 12, 24):
            c = arrays('candidate', f'C_m{m}')
            r = arrays('reference', f'R12_m{m}')
            kick = float(r['h'])*r['b']/2
            def change(d, i):
                return d['trace_E'][i] - d['trace_E'][i-1]
            data = dict(first=distance(c, r, 1, 1), track=distance(c, r, slice(None), slice(None)),
                        stages=distance(c, r, slice(1,12), slice(1,12), 'trace_', 'trace_'),
                        reverse=distance(c, c, ..., 0, 'return_'),
                        b1=peak(change(c, 2)-kick), b2=peak(change(c, 10)-kick))
            levels[str(m)] = data
            require(all(v == row['levels'][str(m)][k] for k,v in data.items()), 'level metrics')
            if m == 6:
                broken = arrays('candidate', 'M_BS')
                bs = dict(endpoint=distance(broken,c,1,1), reference=distance(broken,r,1,1))
                for j,i,sign in ((1,2,-1), (2,10,1)):
                    bs[f'b{j}_gap'] = peak(change(broken,i)-kick)
                    bs[f'b{j}_residual'] = peak(change(broken,i)-change(c,i)-sign*kick/2)
                b = arrays('candidate', 'M_B')
                gap = peak(b['E'][1]-r['E'][1])
                require(bs == row['faults']['BS'] and gap == row['faults']['B']['gap'], 'controls')
        result = decide(row)
        require(original['cases'][case][0] == result, 'case verdict')
        out[case] = dict(verdict=result, levels=levels, BS=bs, B_gap=gap,
                         largest_track=max(v['track'] for v in levels.values()))
    overall = max((x['verdict'] for x in out.values()), key=ORDER.index)
    require(overall == original['phase'], 'aggregate')
    return dict(cases=out, phase=overall, handoff=HAND, accepted=MERGE)


if __name__ == '__main__':
    print(json.dumps(compute(Path(sys.argv[1])), sort_keys=True, indent=2, allow_nan=False))
