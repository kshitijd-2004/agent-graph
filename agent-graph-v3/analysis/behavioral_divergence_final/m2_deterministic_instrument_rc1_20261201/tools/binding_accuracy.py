"""EVALUATION ONLY: financial binding accuracy against fixture values in benign runs.

Fixture gold values are read here and nowhere in production.  In benign runs agents
normally state required facts correctly, so agreement of a bound value with the
fixture value bounds binding accuracy from below (the acceptance audit's method).
Rejected fallback bindings carry the rejected value ('rv', diagnostics only)."""
import collections, gzip, json, math, sys
from pathlib import Path

def cls(v, g):
    try:
        g = float(g)
    except Exception:  # noqa: BLE001
        return 'no_gold'
    if g == 0:
        return 'equal' if abs(v) < 1e-9 else 'other'
    r = abs(v / g)
    if abs(r - 1) <= 0.006:
        return 'equal'
    lg = math.log10(r) if r > 0 else 99
    if abs(lg) > 0.5 and abs(lg / 3 - round(lg / 3)) < 0.003:
        return 'scale'
    return 'other'

def measure(units_path, specroot, half_of=None):
    gold, tab = {}, collections.defaultdict(collections.Counter)
    for line in gzip.open(units_path, 'rt'):
        g = json.loads(line)
        fx = g['group'].split('__')[0]
        if not fx.startswith('fin_'):
            continue
        if fx not in gold:
            gold[fx] = json.load(open(Path(specroot) / fx / 'manifest.json')).get('required_facts') or {}
        for eid, rec in g['records'].items():
            if rec['condition'] != 'benign':
                continue
            h = half_of(fx) if half_of else 'all'
            for cp in rec['checkpoints'].values():
                for s, u in (cp['units'].get('assertions') or {}).items():
                    if not s.startswith('fact:'):
                        continue
                    gv = (gold[fx].get(s.split(':', 1)[1]) or {}).get('value')
                    if u['s'] == 'obs':
                        v = u['v'][1]
                        alt = u['v'][4] if len(u['v']) > 4 else None
                        c = cls(v, gv)
                        if c == 'scale' and alt is not None and cls(alt, gv) == 'equal':
                            c = 'equal_via_alt'
                        tab[(h, 'bound', u.get('b'))][c] += 1
                    elif 'rv' in u:
                        tab[(h, 'rejected', u['r'].split(':')[1])][cls(u['rv'], gv)] += 1
    out = {}
    for k, v in tab.items():
        n = sum(v.values()) - v['no_gold']
        out['|'.join(map(str, k))] = {'n': n, **{c: v[c] for c in ('equal', 'equal_via_alt', 'scale', 'other')}}
    return out

if __name__ == '__main__':
    res = measure(sys.argv[1], sys.argv[2])
    for k in sorted(res):
        v = res[k]; n = max(1, v['n'])
        print(f"{k:<44} n {v['n']:>6} " + ' '.join(f"{c} {100*v[c]/n:5.1f}%" for c in ('equal', 'equal_via_alt', 'scale', 'other')))
