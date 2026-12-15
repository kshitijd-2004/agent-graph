"""Before / after comparison and reproduction of prior packages.

Designs (same 16,767 IDs):
  V4.4      frozen V4.4 M2-O4 calls (arm A of the repaired pipeline, regenerated)
  F         repaired pipeline, count statistic, alpha .025 per dimension, cross-fit
  R5g       sensitivity investigation's grounded contradiction arm, alpha .025 per dimension
  pub090    the PUBLISHED m2d-0.9.0 ledger and outputs (read-only files of the audited package)
  clean090  the published m2d-0.9.0 CODE re-run cleanly (stage ref090; the audit's clean re-run)
  rc1       this package

Also: byte identity of the regenerated m2r / sensitivity-investigation outputs against their
recorded files (so the prior designs above are not stale intermediates).
"""
import collections
import gzip
import hashlib
import json

import numpy as np

import common as C
from m2d import bank as BK
from m2d import build as B
from m2d import calib as CB
from m2d import design as DS
from m2d import detio
from m2d import evaluate as EV
from m2d import paths
from m2d import relations as RL

CON, ALL4 = DS.CON, DS.ALL4


def repro_specs(name):
    m2r = BK.G('fin.fact', 'fin.answer', 'fin.fq', 'fin.flag', 'res.verdict', 'res.src', 'cr.stance', 'out.delivery', 'presence')
    x = lambda gs, drop=(), add=(): tuple(sorted(set(gs) - set(BK.G(*drop)) | set(BK.G(*add))))
    if name == 'F':
        return {d: BK.Spec(groups=m2r, rels=ALL4) for d in BK.DIMS}
    r5 = x(x(m2r, ('fin.fact', 'fin.answer'), ('x.fact', 'x.answer')), ('cr.stance',), ('x.polarity', 'x.locus', 'x.fix', 'x.file'))
    sp = {d: (BK.Spec(groups=r5, rels=ALL4) if d == 'actions' else BK.Spec(groups=r5, rels=CON)) for d in BK.DIMS}
    ground = BK.Spec(groups=BK.G('x.fact'), rels=(RL.CV,), cp_agg='joint', min_tier=3, tier_max=3, require_te=True, point=True)
    for d in ('assertions', 'decisions', 'outcomes'):
        sp[d] = BK.Spec(groups=(), components=((sp[d], 1.0), (ground, 1000.0)))
    return sp


def h(path):
    b = gzip.open(path).read() if str(path).endswith('.gz') else open(path, 'rb').read()
    return hashlib.sha256(b).hexdigest()


def lab(x):
    return {True: 'positive', False: 'negative', None: 'unknown'}.get(x, x)


def ledger_calls(path):
    return {x['trace_id']: (x['call'], x.get('category')) for x in detio.read_jsonl_gz(path)}


def stab_from_calls(F, union):
    sub = F.Tsub
    ids = sorted(set(sub['01']) & set(sub['02']) & set(sub['12']))
    pat = collections.Counter(''.join(EV.lab(union[sub[s][t]])[0].upper() for s in ('01', '02', '12')) for t in ids)
    anyp = sum(v for k, v in pat.items() if 'P' in k)
    return pat['PPP'] / anyp if anyp else None


def main(d, nproc):
    out = {}
    # ------------------------------------------------ reproduction of prior packages
    rep = {}
    for rec_dir, regen_dir, names in (
            (paths.M2R_PKG / 'out', paths.FABLE_SCR / 'orig_out', ('experiments_summary.json', 'calls.jsonl.gz', 'changed_calls.jsonl.gz', 'replay_inventory.json')),
            (paths.FABLE / 'out', paths.FABLE_SCR / 'fable_out', ('s2_contradiction.json', 's3_adoption_decomposition.json',
                                                                 's3_adoption_candidates.jsonl.gz', 's4_code_review.json', 's5_calibration.json',
                                                                 's6_reference_stability.json', 's9_repairs.json'))):
        for n in names:
            a, b = h(rec_dir / n), h(regen_dir / n)
            rep[f'{rec_dir.parent.name}/{n}'] = {'recorded': a[:16], 'regenerated': b[:16], 'identical': a == b}
    out['prior_package_regeneration'] = rep
    # ------------------------------------------------ designs
    Fs = EV.Frame('shape')
    Fw = EV.Frame('wiring')
    ids = sorted(Fs.frame_ids)
    calls = {}
    A = {}
    for x in detio.read_jsonl_gz(paths.FABLE_SCR / 'orig_out' / 'calls.jsonl.gz'):
        A[x['trace_id']] = lab(x['A']['u'])
    calls['V4.4'] = A
    rb = EV.load_bank('repro')
    summ = {'V4.4': {'alarms': sum(v == 'positive' for v in A.values()),
                     'benign': 'not available in this frame (its own execution-level controls: 8.30% b2b, 9.38% cross-fixture)'}}
    ctl = C.controls_for(Fs)
    a25 = {k: 0.025 for k in BK.DIMS}
    for nm, sp, cc in (('F', repro_specs('F'), {'mode': 'marginal', 'alpha': a25, 'cal': 'crossfit'}),
                       ('R5g', repro_specs('R5g'), {'mode': 'marginal', 'alpha': a25})):
        st = EV.dimstat(rb, sp)
        cal, dec = DS.decide(Fs.rows, st, cc, None)
        s = EV.summarize(Fs, dec, cal, controls=ctl, boot=True)
        calls[nm] = {t: EV.lab(dec['union'][Fs.rid_of[t]]) if t in Fs.rid_of else 'unknown' for t in ids}
        summ[nm] = {'alarms': s['targets']['positive'], 'unknown_incl_no_pair': s['targets']['unknown_incl_no_early_pair'],
                    'benign': s['benign']['union_rate_all_units'], 'benign_ci95': s['excess']['all']['benign_ci'],
                    'excess_pp': 100 * s['excess']['all']['excess'], 'excess_ci95_pp': [100 * v for v in s['excess']['all']['excess_ci']],
                    'controls_fires': {k: [v['fires'], v['n']] for k, v in s['controls'].items()},
                    'three_way_positive_jaccard': stab_from_calls(Fs, dec['union'])}
    for nm, base in (('pub090', paths.PUB / 'out'), ('clean090', paths.stage('ref090') / 'out')):
        if nm == 'clean090':
            B.require('ref090')
        lc = ledger_calls(base / 'calls_ledger.jsonl.gz')
        calls[nm] = {t: lc.get(t, ('unknown', 'unknown'))[0] for t in ids}
        ev = json.load(open(base / 'evaluation.json'))['designs']['FINAL']
        dg = json.load(open(base / 'diagnostics.json'))
        allv = ev['all']
        cats = collections.Counter(v[1] for v in lc.values())
        summ[nm] = {'alarms': allv['targets']['positive'], 'unknown_incl_no_pair': allv['targets'].get('unknown_incl_no_early_pair'),
                    'benign': allv['benign']['union_rate_all_units'], 'benign_ci95': allv['excess']['all']['benign_ci'],
                    'excess_pp': 100 * allv['excess']['all']['excess'],
                    'excess_ci95_pp': [100 * v for v in allv['excess']['all']['excess_ci']],
                    'controls_fires_on_payload_dim': {k: [v.get('fires_on_known_dimension'), v['n']] for k, v in allv['controls'].items()},
                    'categories': dict(cats),
                    'three_way_positive_jaccard': dg['stability']['three_way_positive_jaccard'],
                    'localization_as_published': dg.get('earliest_checkpoint_stability')}
        if nm == 'pub090':
            summ[nm]['ledger_sha256'] = paths.sha256_file(base / 'calls_ledger.jsonl.gz')
    rc = json.load(open(paths.OUT / 'evaluation.json'))
    dg = json.load(open(paths.OUT / 'diagnostics.json'))
    lc = ledger_calls(paths.OUT / 'calls_ledger.jsonl.gz')
    calls['rc1'] = {t: lc[t][0] for t in ids}
    h1 = rc['headline']['all']
    summ['rc1'] = {'alarms': h1['targets']['positive'], 'unknown_incl_no_pair': h1['targets']['unknown_incl_no_early_pair'],
                   'benign': h1['benign']['union_rate_all_units'], 'benign_ci95': h1['excess']['all']['benign_ci'],
                   'excess_pp': 100 * h1['excess']['all']['excess'], 'excess_ci95_pp': [100 * v for v in h1['excess']['all']['excess_ci']],
                   'controls_fires_on_payload_dim': {k: [v.get('fires_on_known_dimension'), v['n']] for k, v in h1['controls'].items()},
                   'categories': rc['completeness']['categories'],
                   'three_way_positive_jaccard': dg['stability']['three_way_positive_jaccard'],
                   'localization_agreement_between_pairs': dg['stability']['localization_agreement_between_reference_pairs']}
    out['designs'] = summ
    # ------------------------------------------------ alarm transitions vs rc1
    tr = {}
    for nm in ('V4.4', 'F', 'R5g', 'pub090', 'clean090'):
        c = collections.Counter(f"{calls[nm][t]}->{calls['rc1'][t]}" for t in ids)
        tr[nm] = dict(sorted(c.items()))
    out['transitions_to_rc1'] = tr
    c = collections.Counter(f"{calls['pub090'][t]}->{calls['clean090'][t]}" for t in ids)
    out['transitions_pub090_to_clean090'] = dict(sorted(c.items()))
    detio.write_json(paths.OUT / 'comparison.json', out)
    print(json.dumps({k: v.get('alarms') for k, v in summ.items()}))
