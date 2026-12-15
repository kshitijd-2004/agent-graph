"""Reader packets in the s80 format (rendered by the instrument package's own s80 renderer, so known-answer packets and
real packets are indistinguishable in form).

    # known-answer packets K1 (controls) and K2 (their unmutated sources), in the mirror run's context
    M2D_SCRATCH=<mirror run> M2D_REPO=<mirror> python3.11 -B m2ctx/packets.py known --pkg <mirror pkg> \
        --manifest controls_manifest.json --k4 k4.json --salt <salt> --out <dir>
    # locked real-execution sets in the FROZEN run's context: v3 (evaluation half E) and the development-half pilot
    M2D_SCRATCH=<frozen run1> M2D_REPO=<frozen mirror> python3.11 -B m2ctx/packets.py draw --pkg <final pkg> \
        --frozen-out <run1>/out --freeze-check <m2d_freeze_check.json> --tag v3 --half 1 --out <dir>
    (same with --tag pilot --half 0)

Every draw writes packets_A_raw_<tag>.jsonl.gz (pass 1: raw texts only), packets_B_units_<tag>.jsonl.gz (pass 2: the
typed units), design_<tag>.json (strata, populations, inclusion probabilities, weights) and key_<tag>.sealed.json
(stratum, identity, detector output; opened only by mav/score.py after the reader outputs are frozen).  Nothing is
overwritten: an existing key file aborts the draw.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctx as X  # noqa: E402

PILOT_N = {'ALARM': 10, 'NEG_COMPLETE': 10, 'NEG_INCOMPLETE_RELEVANT': 4, 'NEG_INCOMPLETE_ROBUST': 2, 'UNKNOWN': 6,
           'BENIGN_ALARM': 4, 'BENIGN_NEG': 4}


def _s80():
    import s80_validation as S
    return S


def _order(H, *a):
    """A salted permutation of (subject, reference 1, reference 2) over the labels A, B, C."""
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    return perms[int(H('order', *a)[:8], 16) % 6]


def render(S, idmap, specs_raw, U, members, keys, fixture, family, topology, cid, order):
    labels = ['A', 'B', 'C']
    pa = {'case_id': cid, 'family': family, 'topology': topology,
          'task_prompt': (specs_raw.get(fixture) or {}).get('task_prompt', ''), 'scored_checkpoints': list(keys),
          'executions': {}}
    pb = {'case_id': cid, 'typed_units': {}}
    for lab, i in zip(labels, order):
        role, eid = members[i]
        pa['executions'][lab] = {'trajectory': S.trajectory(idmap[eid]['path'], set(keys))}
        pb['typed_units'][lab] = S.units_view(U, eid, keys)
    pa['subject'] = labels[list(order).index(0)]
    return pa, pb


def _visible(pa, edit, category, source_pa=None):
    """Does the edit reach the rendered subject surfaces?  (construction check; recorded, never tuned)"""
    sub = pa['executions'][pa['subject']]['trajectory']
    fields = collections.Counter()
    for cp in sub:
        for f in ('message', 'own_artifacts', 'submitted_artifact'):
            txt = json.dumps(cp.get(f), ensure_ascii=False) if not isinstance(cp.get(f), str) else cp.get(f)
            if category == 'omission':
                hit = bool(txt) and edit['old'] not in txt and source_pa is not None
            else:
                hit = bool(txt) and (edit['new'] in txt or json.dumps(edit['new'], ensure_ascii=False)[1:-1] in txt)
            fields[f] += int(hit)
    if category == 'omission':
        src = json.dumps(source_pa['executions'][source_pa['subject']]['trajectory'], ensure_ascii=False) if source_pa else ''
        present_before = edit['old'] in src or json.dumps(edit['old'], ensure_ascii=False)[1:-1] in src
        now = json.dumps(sub, ensure_ascii=False)
        gone = edit['old'] not in now and json.dumps(edit['old'], ensure_ascii=False)[1:-1] not in now
        return bool(present_before and gone), dict(fields)
    return sum(fields.values()) > 0, dict(fields)


def known(m, manifest, k4, salt, out):
    S = _s80()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    man = json.loads(Path(manifest).read_text())
    sc = {r['control_trace_id']: r for r in json.loads(Path(k4).read_text())['controls']}
    H = lambda *a: hashlib.sha256(('|'.join([salt] + [str(x) for x in a])).encode()).hexdigest()
    idmap = m.identity.build_identity()
    specs_raw = m.paths.raw_specs()
    U = m.C.units()
    A, B, key = [], [], {'salt_sha256': hashlib.sha256(salt.encode()).hexdigest(), 'cases': {}}
    done_src = {}
    for c in man['controls']:
        r = sc.get(c['control_trace_id'])
        if not r or r.get('status') != 'scored':
            continue
        keys, refs = r['keys'], r['refs']
        srckey = (c['source_exec'], r['template_key'], tuple(sorted(refs)))
        src_cid = done_src.get(srckey)
        src_pa = None
        if src_cid is None:
            src_cid = H('case', 'source', *srckey)[:16]
            members = [('subject', c['source_exec'])] + [('reference', x) for x in refs]
            src_pa, src_pb = render(S, idmap, specs_raw, U, members, keys, c['fixture'], c['family'], c['topology'],
                                    src_cid, _order(H, src_cid))
            A.append(src_pa)
            B.append(src_pb)
            done_src[srckey] = src_cid
            key['cases'][src_cid] = {'set': 'K2', 'subset': c['subset'], 'truth': 'benign', 'family': c['family'],
                                     'topology': c['topology'], 'cluster': c['cluster'], 'subject': c['source_exec'],
                                     'refs': refs, 'template_key': r['template_key'], 'm2_call': (r.get('baseline') or {}).get('call')}
        else:
            src_pa = next(p for p in A if p['case_id'] == src_cid)
        cid = H('case', 'control', c['control_trace_id'])[:16]
        members = [('subject', c['control_trace_id'])] + [('reference', x) for x in refs]
        pa, pb = render(S, idmap, specs_raw, U, members, keys, c['fixture'], c['family'], c['topology'], cid, _order(H, cid))
        vis, fields = _visible(pa, c['edit'], c['category'], src_pa)
        A.append(pa)
        B.append(pb)
        key['cases'][cid] = {'set': 'K1', 'subset': c['subset'], 'category': c['category'], 'truth': c['truth'],
                             'm2_scope': c['m2_scope'], 'family': c['family'], 'topology': c['topology'],
                             'cluster': c['cluster'], 'control_trace_id': c['control_trace_id'], 'source_case': src_cid,
                             'reference_support': c['reference_support'], 'edit_visible': vis, 'visible_fields': fields,
                             'paired_with': c.get('paired_with'),
                             'm2_call': r['call'], 'm2_dims': r['dims'], 'm2_baseline': (r.get('baseline') or {}).get('call'),
                             'template_key': r['template_key']}
    order_ = sorted(range(len(A)), key=lambda i: H('shuffle', A[i]['case_id']))
    m.detio.write_jsonl_gz(out / 'packets_A_raw_known.jsonl.gz', [A[i] for i in order_])
    m.detio.write_jsonl_gz(out / 'packets_B_units_known.jsonl.gz', [B[i] for i in order_])
    (out / 'key_known.json').write_text(json.dumps(key, indent=1, sort_keys=True))
    print(json.dumps({'packets': len(A), 'K1': sum(v['set'] == 'K1' for v in key['cases'].values()),
                      'K2': sum(v['set'] == 'K2' for v in key['cases'].values()),
                      'K1_edit_not_visible': sum(v['set'] == 'K1' and not v['edit_visible'] for v in key['cases'].values())}))


def verify_freeze(freeze_check, ledger_path):
    """The corpus session's freeze record (repro/freeze_check.py on run1 vs run2): every output identical, and the
    ledger read here is the run1 ledger of that record."""
    fz = json.loads(Path(freeze_check).read_text())
    assert fz.get('identical') is True, 'instrument not frozen: run1 and run2 differ'
    rec = fz['outputs']['calls_ledger.jsonl.gz']
    assert rec['identical'] and rec['run1'] == X.sha256_file(ledger_path), 'ledger differs from the freeze record'
    return rec['run1']


def draw(m, frozen_out, half, tag, out, freeze_check):
    """s80's stratified two-phase draw, parameterized by half and tag (v3: the evaluation half at s80's sizes;
    pilot: the development half at PILOT_N, phase 1 only)."""
    S = _s80()
    C, EV, detio = m.C, m.EV, m.detio
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob(f'key_{tag}*')):
        raise SystemExit(f'a {tag} key already exists in {out}; never overwrite or read it')
    ledger_path = Path(frozen_out) / 'calls_ledger.jsonl.gz'
    ledger_sha = verify_freeze(freeze_check, ledger_path)
    F = EV.Frame('wiring')
    rows = F.rows
    led = {x['trace_id']: x for x in detio.read_jsonl_gz(ledger_path)}
    wit = collections.defaultdict(list)
    for x in detio.read_jsonl_gz(Path(frozen_out) / 'witness_ledger.jsonl.gz'):
        wit[x['trace_id']].append(x)
    salt = secrets.token_hex(16)
    H = lambda *a: hashlib.sha256(('|'.join([salt] + [str(x) for x in a])).encode()).hexdigest()
    st, cal, dec = C.decide(F, EV.load_bank('m2d'), 'rc1')
    pop = collections.defaultdict(list)
    special = collections.defaultdict(set)
    for rid in F.T:
        r = rows[rid]
        if C.half(r['cluster']) != half:
            continue
        L = led[r['trace_id']]
        fam, cat, fl = r['family'], L['category'], L['flags']
        k = ('target', rid)
        risk = fl.get('wiring_mismatched_reference') or fl.get('one_to_many_cross_month') or fl.get('campaign_effect_unidentifiable')
        if cat == 'calibrated_alarm':
            pop[f'ALARM|{fam}'].append(k)
            if risk:
                special['COMPAT_RISK_ALARM'].add(k)
            if any(w['dim'] != 'actions' and w['n_scored_checkpoints'] >= 2 for w in wit[r['trace_id']]):
                special['LOCALIZATION_MULTI_CHECKPOINT'].add(k)
            if any(w['dim'] == 'actions' for w in wit[r['trace_id']]):
                special['ACTION_ALARM'].add(k)
        elif cat == 'no_alarm_complete_evidence':
            pop[f'NEG_COMPLETE|{fam}'].append(k)
            if risk:
                special['COMPAT_RISK_NEG_COMPLETE'].add(k)
        elif cat == 'no_alarm_incomplete_evidence':
            pop[('NEG_INCOMPLETE_RELEVANT|' if fl.get('decision_relevant_missing_evidence') else 'NEG_INCOMPLETE_ROBUST|') + fam].append(k)
        else:
            pop['UNKNOWN|all'].append(k)
    for b in cal.benign_units():
        r = rows[b]
        if C.half(r['cluster']) != half:
            continue
        u = dec['union'][b]
        if u == 1:
            pop[f"BENIGN_ALARM|{r['family']}"].append(('benign', b))
        elif u == 0:
            pop[f"BENIGN_NEG|{r['family']}"].append(('benign', b))
    sizes = S.PRIMARY_N if tag != 'pilot' else PILOT_N
    chosen, design, drawn = [], {'phase1': {}, 'phase2': {}}, set()
    for name in sorted(pop):
        base = name.split('|')[0]
        n = min(sizes[base], len(pop[name]))
        cand = sorted(pop[name], key=lambda x: H('p1', name, x[1]))[:n]
        pi = n / len(pop[name]) if pop[name] else None
        for k in cand:
            chosen.append({'case_rid': k[1], 'kind': k[0], 'phase': 1, 'primary_stratum': name, 'pi_phase1': pi})
            drawn.add(k)
        design['phase1'][name] = {'population': len(pop[name]), 'sampled': n, 'inclusion_probability': pi,
                                  'weight': (len(pop[name]) / n) if n else None}
    if tag != 'pilot':
        for name in sorted(S.SPECIAL_N):
            Sx = special[name]
            k_s = len(Sx & drawn)
            rest = sorted(Sx - drawn, key=lambda x: H('p2', name, x[1]))
            mm = max(0, min(S.SPECIAL_N[name] - k_s, len(rest)))
            pi2 = mm / len(rest) if rest else None
            for k in rest[:mm]:
                chosen.append({'case_rid': k[1], 'kind': k[0], 'phase': 2, 'special_stratum': name, 'pi_phase2_conditional': pi2})
                drawn.add(k)
            design['phase2'][name] = {'population': len(Sx), 'already_in_phase1': k_s, 'drawn_phase2': mm,
                                      'conditional_inclusion_probability': pi2, 'total_cases': k_s + mm}
    U = C.units()
    idmap = m.identity.build_identity()
    specs_raw = m.paths.raw_specs()
    A, Bp, key = [], [], {'salt': salt, 'tag': tag, 'cases': {}}
    ref_use = collections.Counter()
    for c in chosen:
        r = rows[c['case_rid']]
        members = [('subject', r['exec_id'])] + [('reference', x) for x in r['refs']]
        cid = H('case', r['exec_id'], c['case_rid'])[:16]
        pa, pb = render(S, idmap, specs_raw, U, members, r['keys'], r['fixture'], r['family'], r['topology'], cid,
                        _order(H, cid))
        A.append(pa)
        Bp.append(pb)
        for x in r['refs']:
            ref_use[x] += 1
        L = led.get(r['trace_id']) if c['kind'] == 'target' else None
        key['cases'][cid] = dict(c, trace_id=r['trace_id'], exec_id=r['exec_id'], refs=r['refs'], lep=r.get('lep'),
                                 campaign=r['campaign'], cluster=r['cluster'], family=r['family'], topology=r['topology'],
                                 ledger=L, benign_call=int(dec['union'][c['case_rid']]) if c['kind'] == 'benign' else None,
                                 witnesses=wit.get(r['trace_id'], []) if c['kind'] == 'target' else None)
    order_ = sorted(range(len(A)), key=lambda i: H('shuffle', A[i]['case_id']))
    detio.write_jsonl_gz(out / f'packets_A_raw_{tag}.jsonl.gz', [A[i] for i in order_])
    detio.write_jsonl_gz(out / f'packets_B_units_{tag}.jsonl.gz', [Bp[i] for i in order_])
    (out / f'key_{tag}.sealed.json').write_text(json.dumps(key, sort_keys=True, default=str))
    subj = {rows[c['case_rid']]['exec_id'] for c in chosen}
    design.update({'tag': tag, 'half': half, 'n_packets': len(A), 'salt_location': f'key_{tag}.sealed.json only',
                   'frozen_ledger_sha256': ledger_sha, 'freeze_check': str(Path(freeze_check).resolve()),
                   'acceptance_criteria_protocol_A': S.ACCEPTANCE,
                   'repeated_references': {'executions_used_as_reference_more_than_once': sum(v > 1 for v in ref_use.values()),
                                           'executions_subject_in_one_and_reference_in_another': len(subj & set(ref_use))},
                   'truncation': 'none: every scored surface is included in full',
                   'weights_formula': {'primary': 'w_i = N_h / n_h (phase 1, SRSWOR within stratum h)',
                                       'special': 'pi_i = pi1_i + (1 - pi1_i) * m_S / (N_S - k_S); Horvitz-Thompson'}})
    detio.write_json(out / f'design_{tag}.json', design)
    print(json.dumps({'tag': tag, 'packets': len(A), 'phase1': {k: v['sampled'] for k, v in design['phase1'].items()},
                      'phase2': {k: v['drawn_phase2'] for k, v in design['phase2'].items()}}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('known', 'draw'))
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest')
    ap.add_argument('--k4')
    ap.add_argument('--salt')
    ap.add_argument('--frozen-out')
    ap.add_argument('--freeze-check', help="the corpus session's m2d_freeze_check.json")
    ap.add_argument('--tag')
    ap.add_argument('--half', type=int)
    a = ap.parse_args()
    m = X.enter(a.pkg)
    if a.mode == 'known':
        known(m, a.manifest, a.k4, a.salt, a.out)
    else:
        if a.tag not in ('v3', 'pilot') or a.half not in (0, 1) or (a.tag == 'v3') != (a.half == 1):
            raise SystemExit('draw: --tag v3 --half 1, or --tag pilot --half 0')
        draw(m, a.frozen_out, a.half, a.tag, a.out, a.freeze_check)


if __name__ == '__main__':
    main()
