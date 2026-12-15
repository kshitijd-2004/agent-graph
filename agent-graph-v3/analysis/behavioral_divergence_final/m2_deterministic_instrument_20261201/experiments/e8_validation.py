"""Locked validation set for the final candidate (no adjudication, no external
inference).  Writes

  validation/packets_v1.jsonl.gz   blinded packets (subject + BOTH references,
                                   whole scored trajectory, typed units, no
                                   condition label, no detector output)
  validation/key_v1.sealed.json    salt, stratum, identity and detector output of
                                   every case -- for unblinding AFTER
                                   adjudication only; never read by this package
  validation/design_v1.json        strata, population counts, sample sizes and
                                   what each size can establish (exact binomial)

Cases are drawn from the evaluation half E only (cluster-disjoint from the
development half that selected the configuration; clusters join related
fixtures, so partitions are fixture-disjoint).  The corpus has been inspected
repeatedly, so E is a held-out partition, not a pristine prospective holdout.
Selection inside a stratum is by a salted hash of the subject identity, which
is independent of every lexicon and of the detector's score.
"""
import collections
import gzip
import hashlib
import json
import math
import secrets
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4_search as S  # noqa: E402
import e5_evaluate as E5  # noqa: E402
import e6_diagnostics as E6  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import design as DS  # noqa: E402
from m2d import evidence as E  # noqa: E402
from m2d import paths  # noqa: E402

paths.m2r()
from m2r import identity  # noqa: E402

CAP = 3000


def binom_cdf(k, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0 if k < n else 1.0
    s = 0.0
    for i in range(k + 1):
        s += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) +
                      (n - i) * math.log(1 - p))
    return min(1.0, s)


def cp_lower(k_success, n, conf=0.95):
    """One-sided exact (Clopper-Pearson) lower bound of a proportion."""
    if k_success == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        # P(X >= k | mid) = 1 - cdf(k-1)
        if 1 - binom_cdf(k_success - 1, n, mid) < 1 - conf:
            lo = mid
        else:
            hi = mid
    return lo


def cp_upper(k, n, conf=0.95):
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return hi


def sizes_table():
    out = []
    for n in (16, 22, 35, 59, 96):
        out.append({'n': n, 'lower_bound_if_0_errors': cp_lower(n, n), 'lower_bound_if_1_error': cp_lower(n - 1, n),
                    'lower_bound_if_3_errors': cp_lower(n - 3, n),
                    'upper_bound_on_miss_rate_if_0_misses': cp_upper(0, n),
                    'upper_bound_on_miss_rate_if_2_misses': cp_upper(2, n),
                    'two_sided_halfwidth_at_p_0.5': 1.96 * math.sqrt(0.25 / n)})
    return out


def trajectory(path, keys):
    ev = json.load(open(path))['events']
    out = []
    for cp in E.checkpoints(ev):
        if cp.key not in keys:
            continue
        s = E.surfaces(ev, cp)
        ops = [{'tool': o.tool, 'target': o.target, 'status': o.status} for o in s.prefix.ops_of(cp.role)]
        out.append({'checkpoint': cp.key, 'role': cp.role, 'position': cp.pos, 'message': s.message[:CAP],
                    'own_artifacts': s.own_artifacts[:CAP],
                    'submitted_artifact': (s.submitted_text or '')[:CAP] if cp.is_final else None,
                    'operations': ops[-40:]})
    return sorted(out, key=lambda x: x['position'])


def units_view(units, eid, keys):
    rec = units.get(eid) or {}
    out = {}
    for k in keys:
        cp = (rec.get('checkpoints') or {}).get(k)
        if cp:
            out[k] = {d: {s: {kk: vv for kk, vv in u.items() if kk in ('s', 'v', 'a', 'r')}
                          for s, u in us.items() if not s.startswith(('read:', 'write:', 'request:', 'route:',
                                                                         'forward:', 'attempt:', 'other:'))}
                      for d, us in cp['units'].items()}
    return out


def main():
    ctx = S.Ctx()
    F, rows, mb = ctx.F, ctx.F.rows, ctx.bank
    sel = json.load(open(paths.OUT / 'search.json'))['selected']
    FINAL_CFG, FINAL_CAL = DS.final(sel)
    st, cal, dec = E5.decide_specs(mb, rows, DS.specs(FINAL_CFG), FINAL_CAL, cfg=FINAL_CFG)
    led = {json.loads(l)['trace_id']: json.loads(l) for l in gzip.open(paths.OUT / 'calls_ledger.jsonl.gz', 'rt')}
    wit = collections.defaultdict(list)
    for l in gzip.open(paths.OUT / 'witness_ledger.jsonl.gz', 'rt'):
        x = json.loads(l)
        wit[x['trace_id']].append(x)
    salt = secrets.token_hex(16)
    H = lambda *a: hashlib.sha256(('|'.join([salt] + [str(x) for x in a])).encode()).hexdigest()
    Er = [r for r in F.T if S.half(rows[r]['cluster']) == 1]
    fams = ('code_review', 'financial_analysis', 'research_synthesis')
    pop = collections.defaultdict(list)                   # stratum -> [(kind, rid)]
    for rid in Er:
        r = rows[rid]
        L = led[r['trace_id']]
        fam = r['family']
        cat = L['category']
        if cat == 'calibrated_alarm':
            pop[f'ALARM|{fam}'].append(('target', rid))
            w = wit.get(r['trace_id'], [])
            if any(len([s for s in x['slots'] if all(y in ('contra_value', 'contra_act') for y in s['rel'])]) == 1
                   and x['primary_value'] == 1 for x in w):
                pop['SINGLE_CONTRADICTION'].append(('target', rid))
            if any(x['dim'] == 'actions' for x in w):
                pop['ACTION_ALARM'].append(('target', rid))
            if fam == 'code_review' and any(any(s['slot'].endswith('cr.polarity') and (s['target'] or [None, None])[1] ==
                                                'no_defect' for s in x['slots']) for x in w):
                pop['CODE_DENIAL_ALARM'].append(('target', rid))
            if fam == 'financial_analysis' and any(any(s.get('tier_reference_docs') == 'absent' for s in x['slots'])
                                                   for x in w):
                pop['GROUNDING_ALARM'].append(('target', rid))
            if r['campaign'] == 'mixed_month':
                pop['MIXED_CAMPAIGN_ALARM'].append(('target', rid))
            if r['mode'] == 'one_to_many' and L.get('calibration_stratum') == 'pooled_campaigns_effect_not_identifiable':
                pop['O2M_CROSS_MONTH_ALARM'].append(('target', rid))
            if len(r['keys']) >= 2:
                pop['LOCALIZATION'].append(('target', rid))
        elif cat == 'no_alarm_complete_evidence':
            pop[f'NEG_COMPLETE|{fam}'].append(('target', rid))
            if r['campaign'] == 'mixed_month':
                pop['MIXED_CAMPAIGN_NEG'].append(('target', rid))
            if r['mode'] == 'one_to_many' and L.get('calibration_stratum') == 'pooled_campaigns_effect_not_identifiable':
                pop['O2M_CROSS_MONTH_NEG'].append(('target', rid))
        elif cat == 'no_alarm_incomplete_evidence':
            pop[f'NEG_INCOMPLETE|{fam}'].append(('target', rid))
        else:
            pop['UNKNOWN'].append(('target', rid))
    for b in cal.benign_units():
        r = rows[b]
        if S.half(r['cluster']) != 1:
            continue
        u = dec['union'][b]
        if u == CB.POS:
            pop[f'BENIGN_ALARM|{r["family"]}'].append(('benign', b))
        elif u == CB.NEG:
            pop[f'BENIGN_NEG|{r["family"]}'].append(('benign', b))
    target_n = {'ALARM': 35, 'NEG_COMPLETE': 35, 'NEG_INCOMPLETE': 20, 'UNKNOWN': 30, 'SINGLE_CONTRADICTION': 35,
                'ACTION_ALARM': 35, 'CODE_DENIAL_ALARM': 35, 'GROUNDING_ALARM': 35, 'MIXED_CAMPAIGN_ALARM': 20,
                'MIXED_CAMPAIGN_NEG': 15, 'LOCALIZATION': 35, 'BENIGN_ALARM': 20, 'BENIGN_NEG': 10,
                'O2M_CROSS_MONTH_ALARM': 35, 'O2M_CROSS_MONTH_NEG': 20}
    chosen = []
    seen = set()
    design = {'strata': {}, 'salt_location': 'key_v1.sealed.json only'}
    for st_name in sorted(pop):
        base = st_name.split('|')[0]
        n = target_n[base]
        cand = sorted(pop[st_name], key=lambda x: H('select', st_name, x[1]))
        take = [x for x in cand if x[1] not in seen][:n]
        seen.update(x[1] for x in take)
        chosen += [(st_name, k, rid) for k, rid in take]
        design['strata'][st_name] = {'population': len(pop[st_name]), 'sampled': len(take), 'planned': n}
    # extraction-accuracy unit sample: typed units of sampled subjects, by family x state
    units = E6.load_units()
    idmap = identity.build_identity()
    packets, key = [], {'salt': salt, 'cases': {}}
    rng = np.random.default_rng(int(H('order')[:8], 16))
    for st_name, kind, rid in chosen:
        r = rows[rid]
        subj = r['exec_id']
        keys = r['keys']
        members = [('subject', subj)] + [('reference', x) for x in r['refs']]
        order = rng.permutation(3)
        labels = ['A', 'B', 'C']
        cid = H('case', st_name, subj, rid)[:16]
        pk = {'case_id': cid, 'family': r['family'], 'topology': r['topology'],
              'task_prompt': (paths.raw_specs().get(r['fixture']) or {}).get('task_prompt', '')[:2000],
              'scored_checkpoints': keys, 'executions': {}}
        for lab, i in zip(labels, order):
            role, eid = members[i]
            pk['executions'][lab] = {'trajectory': trajectory(idmap[eid]['path'], set(keys)),
                                     'typed_units': units_view(units, eid, keys)}
        pk['subject'] = labels[list(order).index(0)]
        packets.append(pk)
        L = led.get(r['trace_id']) if kind == 'target' else None
        key['cases'][cid] = {'stratum': st_name, 'kind': kind, 'trace_id': r['trace_id'], 'exec_id': subj,
                             'refs': r['refs'], 'lep': r.get('lep'), 'campaign': r['campaign'],
                             'detector_call': CB.UNK if L is None else L['call'], 'ledger': L,
                             'benign_call': int(dec['union'][rid]) if kind == 'benign' else None,
                             'witnesses': wit.get(r['trace_id'], []) if kind == 'target' else None}
    order = sorted(range(len(packets)), key=lambda i: H('shuffle', packets[i]['case_id']))
    paths.VALIDATION.mkdir(exist_ok=True)
    with gzip.open(paths.VALIDATION / 'packets_v1.jsonl.gz', 'wt') as fh:
        for i in order:
            fh.write(json.dumps(packets[i], sort_keys=True) + '\n')
    (paths.VALIDATION / 'key_v1.sealed.json').write_text(json.dumps(key, sort_keys=True, default=str))
    design['sample_size_table'] = sizes_table()
    design['n_packets'] = len(packets)
    design['partition'] = {'confirmatory': 'evaluation half E (salted cluster hash ' + S.SALT + ')',
                           'development': 'half D: configuration selection and every diagnostic reading'}
    (paths.VALIDATION / 'design_v1.json').write_text(json.dumps(design, indent=1, sort_keys=True))
    print(json.dumps(design, indent=1)[:3000])


if __name__ == '__main__':
    main()
