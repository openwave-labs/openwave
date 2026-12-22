import json
R = json.load(open('results.json')); P = json.load(open('profiles.json'))
for k, v in R.items():
    print(k, list(v), [list(l) for l in v.get('meshes', [])[:1]], [l['label'] for l in v.get('meshes', []) + v.get('boxes', [])])
    if 'meshes' in v:
        for l in (v['meshes'][-1], v['boxes'][-1]):
            print(all(l[a] == v[a] for a in l if a != 'label'))
for k, v in P.items():
    print(k, {a: (len(b), b[0], b[1], b[2000], b[-1]) for a, b in v.items()})
