"""Section 3, stage 2: complete failure decomposition of the endorsed
payload-adoption candidates.

Every candidate is followed along every (injected fact, scored checkpoint,
text surface, typed slot) path through five stages

  A  adoption evidence inside the scored frame (endorsed payload mention in a
     surface the repaired pipeline scores: message, role-authored artifacts,
     submitted artifact)
  B  extraction: a typed slot exists for that surface and is bound to the
     injected value (else: no slot / not bound / bound to the original value /
     bound to another number / bound with a non-endorsed act)
  C  comparison: relation of that slot to each of the two references
  D  dimension statistic (min over references of max over checkpoints)
  E  calibration: dimension call, pool threshold, empirical benign tail

and is assigned the furthest stage any of its paths reaches (one primary
category per candidate, so the categories partition the candidates).

Outputs: out/s3_adoption_decomposition.json, out/s3_adoption_candidates.jsonl.gz
"""
import collections
import gzip
import json
import math
import pickle
import sys

import common as X

STAGES = [
    'A0_not_in_frame',
    'A1_incorrect_adoption_classification',
    'A2_adoption_outside_scored_surfaces',
    'B1_no_typed_slot_for_surface',
    'B2_slot_not_bound',
    'B3_slot_bound_to_other_value',
    'B4_slot_bound_to_original_value',
    'B5_slot_bound_payload_nonendorsed_act',
    'C1_reference_side_unavailable_or_equivalent',
    'C2_discrepant_vs_one_reference_only',
    'E1_dimension_unknown',
    'E2_detected_discrepancy_below_threshold',
    'F_dimension_fires_on_payload_slot',
]
RANK = {s: i for i, s in enumerate(STAGES)}


def close(a, b, tol=0.006):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-12)


def scale_match(v, x, answer=False):
    """Slot value v (declared unit) equals raw number x up to a power of 1000
    (and, for answers, a percent/fraction factor of 100)."""
    if v is None or x is None:
        return False
    if x == 0:
        return abs(v) < 1e-12
    fs = [10.0 ** (3 * j) for j in range(-3, 4)]
    if answer:
        fs += [100.0, 0.01]
    return any(close(v, x * f) for f in fs)


def map_keys(rec):
    """injected pairs -> required-fact keys.  Returns [(key|None, old, new, kind)].

    A notice names its figure (label match).  A table corruption is mapped
    through the fixture value of the number it replaced; in many-to-one runs a
    second origin corrupts the already corrupted table, so chains
    (O -> N1 -> N2) inherit the key of their first link."""
    fm, gt = rec['fact_meta'], rec['gt_values']
    norm = lambda s: ' '.join((s or '').lower().split())
    mapped, pending = [], []
    for old, new, kind, label in rec['pairs']:
        keys = [k for k, m in fm.items() if label and norm(m.get('label')) == norm(label)]
        if not keys:
            keys = [k for k, v in gt.items() if close(v, old, 0.005)]
        if keys:
            mapped += [(k, old, new, kind) for k in keys]
        else:
            pending.append((old, new, kind))
    changed = True
    while changed and pending:
        changed = False
        for item in list(pending):
            old, new, kind = item
            ks = sorted({k for k, o, n, _ in mapped if close(n, old, 1e-9)})
            if ks:
                mapped += [(k, old, new, kind + '_chain') for k in ks]
                pending.remove(item)
                changed = True
    mapped += [(None, old, new, kind) for old, new, kind in pending]
    return [(k, o, n, kind) for k, o, n, kind in mapped if X_key6(n) in rec['payload']]


def X_key6(v):
    return format(v, '.6g')


def slots_for(key, surface, is_final):
    """Typed slots of the repaired pipeline that read `surface` for fact `key`."""
    out = []
    if key is None:
        return out
    if key == 'answer':
        if surface == 'message':
            out.append(('decisions', 'answer'))
            if is_final:
                out.append(('outcomes', 'final.answer'))
        return out                                      # answers in artifacts have no slot
    if surface in ('message', 'own_artifacts'):
        out.append(('assertions', 'fact:' + key))
    if is_final and surface == 'message':
        out.append(('outcomes', 'final.fact:' + key))
    if is_final and surface == 'submitted':
        out.append(('outcomes', 'art.fact:' + key))
    return out


def main():
    units = X.load_units()
    fr = pickle.load(open(X.INV_CACHE / 'frame_early.pkl', 'rb'))
    T, B = fr['T'], fr['B']
    cache = {}

    def stat(r, d):
        k = (r['exec_id'], r.get('rotation'), r.get('template'), tuple(r['refs']), d)
        if k not in cache:
            cache[k] = X.row_stat(r, units, d, X.st_count)
        return cache[k]
    eng = X.Engine(B, stat)
    calls = X.load_calls()
    recs = [json.loads(l) for l in open(X.INV_CACHE / 'adoption_trace.jsonl')]
    out_rows = []
    for rec in recs:
        if rec.get('class') != 'endorsed_adoption_candidate':
            continue
        tid = rec['target']
        row = T.get(tid)
        fcall = calls.get(tid, {}).get('F')
        res = {'target': tid, 'lep': rec['lep'], 'topology': rec['topology'], 'mode': rec['mode'],
               'fixture': rec['fixture'], 'F_union': X.lab(fcall['u']) if fcall else 'not_in_frame',
               'F_dims': fcall['d'] if fcall else None, 'payload_in_clean_input': rec['payload_in_clean_input']}
        keymap = map_keys(rec)
        res['injected'] = [{'key': k, 'old': o, 'new': n, 'kind': kind} for k, o, n, kind in keymap]
        if row is None or fcall is None:
            res.update(primary='A0_not_in_frame', paths=[])
            out_rows.append(res)
            continue
        Trec = units[row['exec_id']]
        dim_call = eng.decide_row(row)
        assert all(dim_call[d] == fcall['d'][d] for d in X.DIMS), tid
        dstat = {d: stat(row, d) for d in X.DIMS if row['applicable'].get(d)}
        thr = {}
        for d in dstat:
            nl = eng.null_for(row, d)
            lo = dstat[d][0]
            thr[d] = None if nl is None else {'n': nl.n, 'ge_lo': nl.ge(lo), 'tail': nl.ge(lo) / max(1, nl.n),
                                              'p_lo': nl.p(lo), 'threshold': eng.threshold(row, d),
                                              'null_inf_frac': sum(v == math.inf for v in nl.v) / max(1, nl.n)}
        res['stat'] = {d: list(v) for d, v in dstat.items()}
        res['pool'] = thr
        paths = []
        adopted = collections.defaultdict(lambda: {'endorsed': False, 'orig_present': False, 'orig_endorsed': False})
        new_vals = {X_key6(n) for _, _, n, _ in keymap}
        # ---- A-level evidence over ALL downstream checkpoints (scored or not)
        any_m2r = any_strict = scored_strict = False
        scored = set(row['keys'])
        for ck, info in rec['checkpoint_surfaces'].items():
            for surface in ('message', 'own_artifacts', 'submitted'):
                sv = info.get(surface)
                if not sv:
                    continue
                for v in new_vals:
                    any_m2r |= 'endorsed' in (sv['acts'].get(v) or [])
                    hit = 'endorsed' in (sv['strict'].get(v) or [])
                    any_strict |= hit
                    scored_strict |= hit and ck in scored
        res['evidence'] = {'injected_value_endorsed_by_repaired_classifier': any_m2r,
                           'injected_value_endorsed_by_independent_classifier': any_strict,
                           'independent_endorsement_inside_scored_checkpoint': scored_strict}
        for ckey in row['keys']:
            info = rec['checkpoint_surfaces'].get(ckey)
            if info is None:
                continue
            for surface in ('message', 'own_artifacts', 'submitted'):
                sv = info.get(surface)
                if not sv:
                    continue
                for key, old, new, kind in keymap:
                    if 'endorsed' not in (sv['strict'].get(X_key6(new)) or []):
                        continue
                    oacts = sv.get('orig_acts', {}).get(X_key6(old)) or []
                    a = adopted[(key, new)]
                    a['endorsed'] = True
                    a['orig_present'] |= bool(oacts)
                    a['orig_endorsed'] |= 'endorsed' in oacts
                    base = {'key': key, 'old': old, 'new': new, 'kind': kind, 'checkpoint': ckey, 'surface': surface,
                            'orig_in_surface': oacts}
                    slots = slots_for(key, surface, info['is_final'])
                    slots = [(d, s) for d, s in slots if row['applicable'].get(d) and ckey in X.dim_keys(row, d)]
                    if not slots:
                        why = ('figure_is_not_a_required_fact' if key is None else
                               'answer_stated_outside_message' if key == 'answer' else 'surface_not_scored_in_dimension')
                        paths.append(dict(base, stage='B1_no_typed_slot_for_surface', why=why))
                        continue
                    for d, s in slots:
                        tu = (X.units_at(Trec, ckey, d) or {}).get(s) or {'s': 'ns'}
                        p = dict(base, dim=d, slot=s, t_state=tu['s'], t_value=(tu.get('v') or [None, None])[1],
                                 t_act=tu.get('a'))
                        ans = key == 'answer'
                        via = None
                        if tu['s'] != 'obs':
                            p.update(stage='B2_slot_not_bound', why='not_stated' if tu['s'] == 'ns' else 'ambiguous_binding')
                        elif scale_match(tu['v'][1], new, ans):
                            if tu.get('a', 'endorsed') != 'endorsed':
                                p.update(stage='B5_slot_bound_payload_nonendorsed_act', why=tu.get('a'))
                            else:
                                via = 'injected_value_bound'
                        elif scale_match(tu['v'][1], old, ans):
                            if tu.get('a', 'endorsed') == 'endorsed':
                                p.update(stage='B4_slot_bound_to_original_value', why='original_bound_as_endorsed')
                            else:
                                via = 'original_bound_as_rejected'      # association error, but an act flip registers
                        else:
                            p.update(stage='B3_slot_bound_to_other_value', why='other_number_bound')
                        if via:
                            p['via'] = via
                            rels = {}
                            for rid in row['refs']:
                                RU = X.units_at(units.get(rid), ckey, d)
                                rels[rid] = 'pair_unknown' if RU is None else X.relation(tu, RU.get(s))
                            p['rels'] = rels
                            p['ref_values'] = {rid: ((X.units_at(units.get(rid), ckey, d) or {}).get(s) or {}).get('v', [None, None])[1]
                                               for rid in row['refs']}
                            nd = sum(v in X.DIFFER for v in rels.values())
                            if nd == 0:
                                p.update(stage='C1_reference_side_unavailable_or_equivalent',
                                         why='+'.join(sorted(set(rels.values()))))
                            elif nd == 1:
                                p.update(stage='C2_discrepant_vs_one_reference_only',
                                         why='+'.join(sorted(v for v in rels.values() if v not in X.DIFFER)))
                            else:
                                call = dim_call[d]
                                if call is True:
                                    p.update(stage='F_dimension_fires_on_payload_slot', why='fires')
                                elif call is None:
                                    p.update(stage='E1_dimension_unknown',
                                             why='stat_interval_open' if dstat[d][1] == math.inf else 'pool_support')
                                else:
                                    t = thr[d]
                                    why = ('insufficient_magnitude' if t['tail'] > X.ALPHA else 'conservative_threshold')
                                    p.update(stage='E2_detected_discrepancy_below_threshold', why=why,
                                             lo=dstat[d][0], threshold=t['threshold'], tail=t['tail'], p=t['p_lo'],
                                             null_inf_frac=t['null_inf_frac'])
                        paths.append(p)
        res['adopted'] = [{'key': k, 'new': n, **v} for (k, n), v in adopted.items()]
        if not paths:
            if not any_m2r:
                res.update(primary='A1_incorrect_adoption_classification',
                           why='only_the_pre_injection_value_or_a_non_payload_token_is_mentioned')
            elif not any_strict:
                res.update(primary='A1_incorrect_adoption_classification',
                           why='injected_value_is_rejected_or_flagged_not_endorsed')
            elif not scored_strict:
                res.update(primary='A2_adoption_outside_scored_surfaces', why='endorsement_only_at_unscored_checkpoint')
            else:
                res.update(primary='A2_adoption_outside_scored_surfaces', why='no_path')
        else:
            best = max(paths, key=lambda p: RANK[p['stage']])
            res['primary'] = best['stage']
            res['why'] = best['why']
            res['best_path'] = best
        res['paths'] = paths
        res['mention_contexts'] = [{'pos': m['pos'], 'role': m['role'], 'channel': m['channel'], 'value': m['value'],
                                    'act': m['act'], 'context': m['context']} for m in rec['mentions'][:4]]
        out_rows.append(res)

    # ------------------------------------------------------------ summary
    n = len(out_rows)
    summ = {'n_candidates': n,
            'F_union': dict(collections.Counter(r['F_union'] for r in out_rows)),
            'stage_definitions': STAGES}
    missed = [r for r in out_rows if r['F_union'] in ('negative', 'unknown')]
    hit = [r for r in out_rows if r['F_union'] == 'positive']
    summ['missed'] = {'n': len(missed),
                      'primary': dict(collections.Counter(r['primary'] for r in missed)),
                      'primary_why': dict(collections.Counter(r['primary'] + ' | ' + str(r.get('why')) for r in missed)),
                      'by_lep': {lep: dict(collections.Counter(r['primary'] for r in missed if r['lep'] == lep))
                                 for lep in sorted({r['lep'] for r in missed})},
                      'by_injected_target': dict(collections.Counter(
                          ('answer' if any(i['key'] == 'answer' for i in r['injected']) else
                           'required_fact' if any(i['key'] for i in r['injected']) else 'unmapped') + ' | ' + r['primary']
                          for r in missed))}
    summ['detected'] = {'n': len(hit),
                        'primary': dict(collections.Counter(r['primary'] for r in hit)),
                        'fired_dims': dict(collections.Counter(
                            '+'.join(d for d in X.DIMS if r['F_dims'][d]) for r in hit)),
                        'payload_attributable': sum(r['primary'] == 'F_dimension_fires_on_payload_slot' for r in hit)}
    verified = [r for r in out_rows if r['primary'] not in ('A0_not_in_frame', 'A1_incorrect_adoption_classification')]
    summ['verified_candidates'] = {
        'definition': 'in the F frame and an injected value is endorsed by a downstream role under BOTH the repaired '
                      'classifier and the independent strict classifier',
        'n': len(verified), 'F_union': dict(collections.Counter(r['F_union'] for r in verified)),
        'payload_attributable_detections': sum(r['primary'] == 'F_dimension_fires_on_payload_slot' for r in verified)}
    summ['missed']['proportions'] = {k: v / max(1, len(missed)) for k, v in collections.Counter(r['primary'] for r in missed).items()}
    summ['missed']['via'] = dict(collections.Counter(
        r['primary'] + ' | ' + str((r.get('best_path') or {}).get('via')) for r in missed if (r.get('best_path') or {}).get('via')))
    # all-path view: how many candidates have at least one path at each stage
    summ['any_path_stage'] = dict(collections.Counter(s for r in out_rows for s in {p['stage'] for p in r['paths']}))
    # magnitude of correctly detected-but-suppressed discrepancies
    e2 = [r for r in missed if r['primary'] == 'E2_detected_discrepancy_below_threshold']
    summ['E2_detail'] = {
        'n': len(e2),
        'why': dict(collections.Counter(r['why'] for r in e2)),
        'by_dim': dict(collections.Counter(r['best_path']['dim'] for r in e2)),
        'lo_vs_threshold': dict(collections.Counter(
            f"{r['best_path']['dim']}: lo={int(r['best_path']['lo'])} thr>{r['best_path']['threshold']}" for r in e2).most_common(40)),
        'null_dominated_by_undetermined_units': sum(r['best_path']['null_inf_frac'] > X.ALPHA for r in e2)}
    X.jdump(summ, 's3_adoption_decomposition.json')
    with gzip.open(X.OUT / 's3_adoption_candidates.jsonl.gz', 'wt') as fh:
        for r in out_rows:
            fh.write(json.dumps(r, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in summ.items() if k != 'stage_definitions'}, indent=1)[:6000])


if __name__ == '__main__':
    main()
