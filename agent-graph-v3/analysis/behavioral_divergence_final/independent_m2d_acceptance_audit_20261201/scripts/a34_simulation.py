"""Finite-sample behaviour of the published two-stage (per-dimension LOCO p-values -> joint OR threshold) procedure on
synthetic EXCHANGEABLE data with heavy ties, small pools and dependent dimensions, using the auditor's engine.
Each cluster contributes one benign calibration unit and one null 'target' drawn from the same distribution."""
import sys
import numpy as np
import aud
def simulate(n, reps, B, seed, tie, cluster_has_unit=True, w=aud.W_FINAL):
    rng = np.random.default_rng(seed)
    fp = tot = 0
    for _ in range(reps):
        rows, st = [], {d: {} for d in aud.DIMS}
        rid = 0
        for c in range(n):
            for kind in ('benign', 'target'):
                cl = f'c{c}' if (kind == 'benign' or cluster_has_unit) else f't{c}'
                rows.append({'rid': rid, 'kind': kind, 'cluster': cl, 'template_key': 't', 'template': 't', 'exec_id': f'e{rid}', 'rotation': 0,
                             'refs_shape_matched': True, 'campaign': 'same_month'})
                z = rng.normal(size=5)
                for i, d in enumerate(aud.DIMS):
                    v = float(max(0, np.floor(tie * (0.6 * z[4] + 0.8 * z[i]))))        # discrete, zero-inflated, positively dependent
                    st[d][rid] = (v, v)
                rid += 1
        res, _ = aud.run(rows, st, B=B, w=w, stage2='template')
        t = [r['rid'] for r in rows if r['kind'] == 'target']
        fp += sum(res[x]['call'] == 'positive' for x in t); tot += len(t)
    return fp / tot, tot
print('null targets exchangeable with calibration units; realized execution-level alarm rate')
for B in (0.05, 0.10):
    for n in (40, 60, 100, 300):
        for tie in (1.0, 3.0):
            a, tot = simulate(n, max(40, 6000 // n), B, 1, tie)
            b, _ = simulate(n, max(40, 6000 // n), B, 2, tie, cluster_has_unit=False)
            se = (a * (1 - a) / tot) ** 0.5
            print(f'   B={B:<5} pool n={n:<4} ties={"heavy" if tie == 1 else "light"}: own cluster holds a unit {100*a:5.2f}% | cluster without unit {100*b:5.2f}%  (MC se ~{100*se:.2f})')
