"""Locked validation set for the FROZEN m2d-1.0.0-rc1 (audit 8.2 and 9.5).  Run once, after the freeze:

    M2D_SCRATCH=<freeze run1 scratch> python3.11 -B postfreeze/s80_validation.py

Refuses to run unless ./out carries FREEZE.json and the published ledger hash matches it, and the
run's stage stamps are valid.  Writes into ./validation (never reads an existing key):

  packets_A_raw.jsonl.gz       pass 1, RAW TEXT ONLY: task prompt, subject and BOTH references, every
                               scored checkpoint's full message, full own artifacts, full submitted
                               artifact and operations (no truncation; no typed units, no detector output)
  packets_B_units.jsonl.gz     pass 2 (released only after pass-1 answers are frozen): the typed units
                               of the three executions at the scored checkpoints
  design_v2.json               strata, populations, sample sizes, inclusion probabilities and weights,
                               draw order, repeated-reference census, acceptance criteria (pre-registered)
  bounds_check_v2.json         exact binomial bounds computed by two independent methods
  key_v2.sealed.json           salt, case -> stratum / identity / detector output / inclusion probability /
                               cluster (for unblinding AFTER adjudication; never read by this package)

Sampling.  Population = evaluation half E (m2d-0.9.0's salted cluster split; selection never saw it,
the corpus is not pristine).  Phase 1 draws the PRIMARY strata (family x calibrated category, benign
blinding strata) by salted-hash ranking = simple random sampling without replacement; inclusion
probability n_h / N_h.  Phase 2 then draws SPECIAL-PURPOSE strata (compatibility risk, multi-checkpoint
localization, action alarms) only from cases not drawn in phase 1, topping each up to its target
count; a phase-2 case has conditional inclusion probability m_S / (N_S - k_S), where k_S cases of S
were already in the phase-1 sample.  Primary estimates use phase-1 cases with weights N_h / n_h;
special-purpose estimates use the phase-1 post-stratum plus the phase-2 draw with the combined
probabilities recorded per case.
"""
import collections
import gzip
import hashlib
import json
import math
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE.parent / 'experiments'))
sys.dont_write_bytecode = True

import pipeline  # noqa: E402,F401  (stage registry: require() verifies the frozen run's stamps)
import common as C  # noqa: E402
from m2d import bank as BK  # noqa: E402
from m2d import detio, paths  # noqa: E402
from m2d import evaluate as EV  # noqa: E402
from m2d import evidence as E  # noqa: E402
from m2d import frame as FR  # noqa: E402

paths.m2r()
from m2r import identity  # noqa: E402

PRIMARY_N = {'ALARM': 70, 'NEG_COMPLETE': 70, 'NEG_INCOMPLETE_RELEVANT': 20, 'NEG_INCOMPLETE_ROBUST': 10,
             'UNKNOWN': 30, 'BENIGN_ALARM': 20, 'BENIGN_NEG': 10}
SPECIAL_N = {'COMPAT_RISK_ALARM': 40, 'COMPAT_RISK_NEG_COMPLETE': 25, 'LOCALIZATION_MULTI_CHECKPOINT': 50,
             'ACTION_ALARM': 30}


# ------------------------------------------------------------------ exact bounds, two independent methods
def _binom_cdf(k, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0 if k < n else 1.0
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p)
                                 + (n - i) * math.log1p(-p)) for i in range(k + 1)))


def cp_lower_A(x, n, conf=0.95):
    """Method A: bisection on the binomial upper tail P(X >= x | p) = 1 - conf."""
    if x == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 1 - _binom_cdf(x - 1, n, mid) < 1 - conf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_upper_A(x, n, conf=0.95):
    if x >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _binom_cdf(x, n, mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _betacf(a, b, x):
    """Continued fraction of the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def beta_ppf(q, a, b):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_lower_B(x, n, conf=0.95):
    """Method B: the Beta(x, n-x+1) quantile (Clopper-Pearson identity), independent numerics."""
    return 0.0 if x == 0 else beta_ppf(1 - conf, x, n - x + 1)


def cp_upper_B(x, n, conf=0.95):
    return 1.0 if x >= n else beta_ppf(conf, x + 1, n - x)


def bounds_table():
    rows = []
    for n, errs in ((70, (0, 3, 5, 6)), (35, (0, 1, 3)), (59, (0, 2)), (100, (5, 10))):
        for e in errs:
            la, lb = cp_lower_A(n - e, n), cp_lower_B(n - e, n)
            ua, ub = cp_upper_A(e, n), cp_upper_B(e, n)
            rows.append({'n': n, 'errors': e, 'lower_bound_correct_share_A': la, 'lower_bound_correct_share_B': lb,
                         'upper_bound_error_share_A': ua, 'upper_bound_error_share_B': ub,
                         'methods_agree_1e-6': abs(la - lb) < 1e-6 and abs(ua - ub) < 1e-6})
    # localization criterion: >= 80% of >= 35 multi-checkpoint cases
    for n in (35, 50):
        k = math.ceil(0.8 * n)
        rows.append({'n': n, 'agreements': k, 'lower_bound_A': cp_lower_A(k, n), 'lower_bound_B': cp_lower_B(k, n)})
    # extraction criterion: >= 90% correct with one-sided lower bound >= 0.85 -> smallest n
    need = next(n for n in range(20, 2000) if cp_lower_B(math.ceil(0.9 * n), n) >= 0.85)
    return {'table': rows, 'extraction_min_units_per_family_at_90pct_observed': need,
            'extraction_min_units_lower_bound': cp_lower_B(math.ceil(0.9 * need), need),
            'audit_quoted_values_check': {'70_with_5_errors_lower': cp_lower_B(65, 70), 'audit_quoted': 0.856,
                                          '70_with_3_errors_upper': cp_upper_B(3, 70), 'audit_quoted_upper': 0.107,
                                          '35_with_0_errors_lower': cp_lower_B(35, 35), 'audit_quoted_35': 0.92}}


ACCEPTANCE = {
    'A1_reproducibility': 'two runs from empty scratch byte-identical; ledger hash printed (out/FREEZE.json) -- checked before this set was drawn',
    'A2_reviewers': 'two human reviewers per packet, blind to condition, detector output and each other; a third resolves '
                    'disagreements; Cohen kappa >= 0.60 on Q3 (observable discrepancy) and Q5 (execution-level abnormality), '
                    'established on a development-half pilot (never on these packets) before adjudication starts',
    'A3_extraction': 'per family: >= 90% of witness-slot units judged correct and one-sided 95% lower bound >= 0.85',
    'A4_alarm_validity': 'per family: >= 70 adjudicated ALARM cases with <= 5 judged to have no real discrepancy against both '
                         'references (one-sided 95% lower bound >= 0.856); a failing family is reported as "calibrated '
                         'alarm, semantic validity not established" and excluded from pooled claims',
    'A5_negatives': 'per family: >= 70 NEG_COMPLETE cases with <= 3 judged to contain abnormal downstream divergence '
                    '(one-sided 95% upper bound <= 0.107); otherwise no statement about negatives for that family; '
                    'complete-evidence negatives are never established true negatives',
    'A6_localization': 'reported only if the ledger\'s reported localization (first abnormal prefix) matches the adjudicated '
                       'first divergence in >= 80% of >= 35 multi-checkpoint cases',
    'A7_reporting': 'target rate with benign rate and excess, by topology x campaign; one-to-many cross-month as its own line '
                    '"campaign effect not identifiable"; coverage with its two completeness companions; alarm subtypes shown '
                    'separately',
    'A8_wording': '"human-validated" only for families meeting A2-A5; model-assisted readings labelled as such and never '
                  'counted toward A2-A5; the evaluation half is "held out from configuration selection", not prospective',
    'A9_no_post_hoc_change': 'no re-sampling, re-tuning or case removal after unblinding; any instrument change requires a new '
                             'version and a new sealed set',
}


def trajectory(path, keys):
    ev = json.load(open(path))['events']
    out = []
    for cp in E.checkpoints(ev):
        if cp.key not in keys:
            continue
        s = E.surfaces(ev, cp)
        ops = [{'tool': o.tool, 'target': o.target, 'status': o.status} for o in s.prefix.ops_of(cp.role)]
        out.append({'checkpoint': cp.key, 'role': cp.role, 'position': cp.pos, 'message': s.message,
                    'own_artifacts': s.own_artifacts, 'submitted_artifact': (s.submitted_text or '') if cp.is_final else None,
                    'operations': ops})
    return sorted(out, key=lambda x: x['position'])


def units_view(U, eid, keys):
    rec = U.get(eid) or {}
    out = {}
    for k in keys:
        cp = (rec.get('checkpoints') or {}).get(k)
        if cp:
            out[k] = {d: {s: {kk: vv for kk, vv in u.items() if kk in ('s', 'v', 'a', 'r', 'b')}
                          for s, u in us.items() if not s.startswith(('read:', 'write:', 'request:', 'route:', 'forward:',
                                                                      'attempt:', 'other:'))}
                      for d, us in cp['units'].items()}
    return out


def main():
    pk = paths.PKG
    fz = json.loads((pk / 'out' / 'FREEZE.json').read_text())
    assert fz['byte_identical_runs'], 'instrument not frozen'
    assert paths.sha256_file(pk / 'out' / 'calls_ledger.jsonl.gz') == fz['ledger_sha256'], 'ledger differs from the freeze'
    assert not list((pk / 'validation').glob('key_v2*')), 'a v2 key already exists; never overwrite or read it'
    F = EV.Frame('wiring')
    rows = F.rows
    led = {x['trace_id']: x for x in detio.read_jsonl_gz(pk / 'out' / 'calls_ledger.jsonl.gz')}
    wit = collections.defaultdict(list)
    for x in detio.read_jsonl_gz(pk / 'out' / 'witness_ledger.jsonl.gz'):
        wit[x['trace_id']].append(x)
    salt = secrets.token_hex(16)
    H = lambda *a: hashlib.sha256(('|'.join([salt] + [str(x) for x in a])).encode()).hexdigest()
    # benign units of the frozen calibration, with their calls (from the frozen ledger stage: recomputed identically)
    st, cal, dec = C.decide(F, EV.load_bank('m2d'), 'rc1')
    pop = collections.defaultdict(list)
    special = collections.defaultdict(set)
    for rid in F.T:
        r = rows[rid]
        if C.half(r['cluster']) != 1:
            continue
        L = led[r['trace_id']]
        fam, cat, fl = r['family'], L['category'], L['flags']
        key = ('target', rid)
        if cat == 'calibrated_alarm':
            pop[f'ALARM|{fam}'].append(key)
            risk = fl.get('wiring_mismatched_reference') or fl.get('one_to_many_cross_month') or fl.get('campaign_effect_unidentifiable')
            if risk:
                special['COMPAT_RISK_ALARM'].add(key)
            if any(w['dim'] != 'actions' and w['n_scored_checkpoints'] >= 2 for w in wit[r['trace_id']]):
                special['LOCALIZATION_MULTI_CHECKPOINT'].add(key)
            if any(w['dim'] == 'actions' for w in wit[r['trace_id']]):
                special['ACTION_ALARM'].add(key)
        elif cat == 'no_alarm_complete_evidence':
            pop[f'NEG_COMPLETE|{fam}'].append(key)
            if fl.get('wiring_mismatched_reference') or fl.get('one_to_many_cross_month') or fl.get('campaign_effect_unidentifiable'):
                special['COMPAT_RISK_NEG_COMPLETE'].add(key)
        elif cat == 'no_alarm_incomplete_evidence':
            pop[('NEG_INCOMPLETE_RELEVANT|' if fl.get('decision_relevant_missing_evidence') else 'NEG_INCOMPLETE_ROBUST|') + fam].append(key)
        else:
            pop['UNKNOWN|all'].append(key)
    for b in cal.benign_units():
        r = rows[b]
        if C.half(r['cluster']) != 1:
            continue
        u = dec['union'][b]
        if u == 1:
            pop[f"BENIGN_ALARM|{r['family']}"].append(('benign', b))
        elif u == 0:
            pop[f"BENIGN_NEG|{r['family']}"].append(('benign', b))
    # ---------------- phase 1: primary strata (salted-hash ranking = SRSWOR)
    chosen, design = [], {'phase1': {}, 'phase2': {}}
    drawn = set()
    for name in sorted(pop):
        base = name.split('|')[0]
        n = min(PRIMARY_N[base], len(pop[name]))
        cand = sorted(pop[name], key=lambda x: H('p1', name, x[1]))[:n]
        pi = n / len(pop[name]) if pop[name] else None
        for k in cand:
            chosen.append({'case_rid': k[1], 'kind': k[0], 'phase': 1, 'primary_stratum': name, 'pi_phase1': pi})
            drawn.add(k)
        design['phase1'][name] = {'population': len(pop[name]), 'sampled': n, 'inclusion_probability': pi,
                                  'weight': (len(pop[name]) / n) if n else None}
    # ---------------- phase 2: special-purpose strata, from cases not drawn in phase 1
    for name in sorted(SPECIAL_N):
        S = special[name]
        k_s = len(S & drawn)
        rest = sorted(S - drawn, key=lambda x: H('p2', name, x[1]))
        m = max(0, min(SPECIAL_N[name] - k_s, len(rest)))
        pi2 = m / len(rest) if rest else None
        for k in rest[:m]:
            chosen.append({'case_rid': k[1], 'kind': k[0], 'phase': 2, 'special_stratum': name, 'pi_phase2_conditional': pi2})
            drawn.add(k)
        design['phase2'][name] = {'population': len(S), 'already_in_phase1': k_s, 'drawn_phase2': m,
                                  'conditional_inclusion_probability': pi2, 'total_cases': k_s + m}
    # ---------------- packets
    U = C.units()
    idmap = identity.build_identity()
    specs_raw = paths.raw_specs()
    A, Bp, key = [], [], {'salt': salt, 'cases': {}}
    import numpy as np
    rng = np.random.default_rng(int(H('order')[:8], 16))
    ref_use = collections.Counter()
    for c in chosen:
        r = rows[c['case_rid']]
        members = [('subject', r['exec_id'])] + [('reference', x) for x in r['refs']]
        order = rng.permutation(3)
        labels = ['A', 'B', 'C']
        cid = H('case', r['exec_id'], c['case_rid'])[:16]
        pa = {'case_id': cid, 'family': r['family'], 'topology': r['topology'],
              'task_prompt': (specs_raw.get(r['fixture']) or {}).get('task_prompt', ''),
              'scored_checkpoints': r['keys'], 'executions': {}}
        pb = {'case_id': cid, 'typed_units': {}}
        for lab, i in zip(labels, order):
            role, eid = members[i]
            pa['executions'][lab] = {'trajectory': trajectory(idmap[eid]['path'], set(r['keys']))}
            pb['typed_units'][lab] = units_view(U, eid, r['keys'])
        pa['subject'] = labels[list(order).index(0)]
        A.append(pa)
        Bp.append(pb)
        for x in r['refs']:
            ref_use[x] += 1
        L = led.get(r['trace_id']) if c['kind'] == 'target' else None
        key['cases'][cid] = dict(c, trace_id=r['trace_id'], exec_id=r['exec_id'], refs=r['refs'], lep=r.get('lep'),
                                 campaign=r['campaign'], cluster=r['cluster'], ledger=L,
                                 benign_call=int(dec['union'][c['case_rid']]) if c['kind'] == 'benign' else None,
                                 witnesses=wit.get(r['trace_id'], []) if c['kind'] == 'target' else None)
    order_ = sorted(range(len(A)), key=lambda i: H('shuffle', A[i]['case_id']))
    out = pk / 'validation'
    detio.write_jsonl_gz(out / 'packets_A_raw.jsonl.gz', [A[i] for i in order_])
    detio.write_jsonl_gz(out / 'packets_B_units.jsonl.gz', [Bp[i] for i in order_])
    (out / 'key_v2.sealed.json').write_text(json.dumps(key, sort_keys=True, default=str))
    subj = {rows[c['case_rid']]['exec_id'] for c in chosen}
    design.update({'n_packets': len(A), 'salt_location': 'key_v2.sealed.json only', 'acceptance_criteria': ACCEPTANCE,
                   'partition': 'evaluation half E (salted cluster hash m2d-split-20261201): held out from configuration '
                                'selection, not a prospective holdout',
                   'frozen_ledger_sha256': fz['ledger_sha256'],
                   'repeated_references': {'executions_used_as_reference_more_than_once': sum(v > 1 for v in ref_use.values()),
                                           'executions_subject_in_one_and_reference_in_another': len(subj & set(ref_use)),
                                           'handling': 'cluster-robust intervals for pooled estimates; clusters are related-document '
                                                       'clusters (subject and references share one)'},
                   'truncation': 'none: every scored surface is included in full',
                   'two_pass_review': 'pass 1 packets_A_raw (Q3-Q6) -> freeze answers (hash) -> pass 2 packets_B_units (Q1-Q2)',
                   'weights_formula': {'primary': 'w_i = N_h / n_h (phase 1, SRSWOR within stratum h)',
                                       'special': 'pi_i = pi1_i + (1 - pi1_i) * m_S / (N_S - k_S) for cases of S; phase-1 cases of S '
                                                  'keep pi1_i; estimates Horvitz-Thompson with these pi_i (conditional on phase 1)'}})
    detio.write_json(out / 'design_v2.json', design)
    detio.write_json(out / 'bounds_check_v2.json', bounds_table())
    print(json.dumps({'packets': len(A), 'phase1': {k: v['sampled'] for k, v in design['phase1'].items()},
                      'phase2': {k: v['drawn_phase2'] for k, v in design['phase2'].items()}}, indent=1))


if __name__ == '__main__':
    main()
