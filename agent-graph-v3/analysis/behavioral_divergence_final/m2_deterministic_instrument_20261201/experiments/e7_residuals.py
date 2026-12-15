"""Remaining-sensitivity decomposition (EVALUATION ONLY: injected values are
read here to trace each financial adoption candidate, never by the detector).

Every verified financial adoption candidate is followed along every
(injected fact, scored checkpoint, dimension, typed slot) path of the final
candidate and assigned the FURTHEST stage any path reaches, so categories
partition the candidates:

  construct_adoption_outside_scored_surfaces   no endorsement of the injected
        value inside a scored downstream checkpoint (independent classifier)
  extraction_no_typed_slot_bound               the value is endorsed in a scored
        surface but no typed slot binds it (not stated / unavailable)
  incorrect_binding                            the slot binds another number, or
        the replaced original as endorsed
  reference_side_unavailable                   the payload slot is bound but a
        reference unit is unavailable
  reference_disagreement                       discrepant against one reference
        only (the other states an equivalent value or is silent)
  semantic_equivalence_tolerance               discrepant only below the numeric
        tolerance of the final statistic (< 2% relative)
  registered_below_threshold_grounded          discrepant against both
        references, value present in a reference-read document (no grounding
        promotion), dimension statistic below its calibrated threshold
  registered_below_threshold_ungrounded        as above but value absent from
        reference documents: benign variability at that score level
  dimension_unknown                            undetermined statistic / support
  detected_other_dimension                     alarm, but not on a dimension
        holding the adopted value
  detected_on_payload_dimension                alarm on a dimension holding it

Also: per-candidate transitions against F, R5, R5g and the frozen V4.4 calls.
Output: out/residuals.json
"""
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4_search as S  # noqa: E402
import e5_evaluate as E5  # noqa: E402
import e6_diagnostics as E6  # noqa: E402
from m2d import bank as BK  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import controls as CT  # noqa: E402
from m2d import design as DS  # noqa: E402
from m2d import evaluate as EV  # noqa: E402
from m2d import grounding as GR  # noqa: E402
from m2d import paths  # noqa: E402
from m2d import relations as RL  # noqa: E402

ORDER = ['construct_adoption_outside_scored_surfaces', 'extraction_no_typed_slot_bound', 'incorrect_binding',
         'reference_side_unavailable', 'reference_disagreement', 'semantic_equivalence_tolerance',
         'registered_below_threshold_grounded', 'registered_below_threshold_ungrounded', 'dimension_unknown',
         'detected_other_dimension', 'detected_on_payload_dimension']
RANK = {k: i for i, k in enumerate(ORDER)}


def main():
    ctx = S.Ctx()
    F, rows, mb = ctx.F, ctx.F.rows, ctx.bank
    sel = json.load(open(paths.OUT / 'search.json'))['selected']
    FINAL_CFG, FINAL_CAL = DS.final(sel)
    st, cal, dec = E5.decide_specs(mb, rows, DS.specs(FINAL_CFG), FINAL_CAL, cfg=FINAL_CFG)
    min_mag = FINAL_CFG.get('min_mag', 1)
    ctl = json.load(open(paths.OUT / 'controls.json'))['fin_adoption']
    cands = {json.loads(l)['target']: json.loads(l) for l in
             gzip.open(paths.FABLE_SCR / 'fable_out' / 's3_adoption_candidates.jsonl.gz', 'rt')}
    units = E6.load_units()
    docs = GR.DocStore()
    sp = paths.specs()
    out_rows = []
    cat = collections.Counter()
    for tid in ctl['ids']:
        rid = F.rid_of.get(tid)
        c = cands[tid]
        if rid is None:
            cat['not_in_frame'] += 1
            continue
        r = rows[rid]
        fired = {d for d in BK.DIMS if dec['dims'][d][rid] == CB.POS}
        known = set(ctl['dims_m2d'].get(tid, []))
        if fired & known:
            best = 'detected_on_payload_dimension'
        elif fired:
            best = 'detected_other_dimension'
        else:
            best = None
            ev = c.get('evidence') or {}
            if not ev.get('independent_endorsement_inside_scored_checkpoint'):
                best = 'construct_adoption_outside_scored_surfaces'
            T = units.get(r['exec_id'])
            R = [units.get(x) for x in r['refs']]
            shas = {x[1] for ref in R for x in (ref.get('src_docs') or [])}
            facts = (sp.get(r['fixture']) or {}).get('required_facts') or {}
            for inj in c.get('injected') or []:
                key, old, new = inj.get('key'), inj.get('old'), inj.get('new')
                if key is None:
                    continue
                for d in ('assertions', 'decisions', 'outcomes'):
                    if not (r.get('applicable') or {}).get(d):
                        continue
                    for ck in BK.dim_keys(r, d):
                        U = BK.units_at(T, ck, d) or {}
                        V = [BK.units_at(x, ck, d) or {} for x in R]
                        for s, u in U.items():
                            if CT._key(s) != key:
                                continue
                            stage = 'extraction_no_typed_slot_bound'
                            if u.get('s') == 'obs' and u['v'][0] == 'N':
                                endorsed = u.get('a', 'endorsed') == 'endorsed'
                                hit = (CT.scale_match(u['v'][1], new, key == 'answer') and endorsed) or \
                                      (CT.scale_match(u['v'][1], old, key == 'answer') and not endorsed)
                                if not hit:
                                    stage = 'incorrect_binding'
                                else:
                                    rels = [RL.relation(u, v.get(s)) for v in V]
                                    codes = [x[0] for x in rels]
                                    if any(x == RL.NA for x in codes):
                                        stage = 'reference_side_unavailable'
                                    elif not all(x in (RL.CV, RL.CA, RL.NOVEL, RL.OMIT) for x in codes):
                                        stage = 'reference_disagreement'
                                    elif all(x == RL.CV for x in codes) and min_mag > 1 and \
                                            any(m < min_mag for _, m, _ in rels):
                                        stage = 'semantic_equivalence_tolerance'
                                    else:
                                        dcode = dec['dims'][d][rid]
                                        if dcode == CB.UNK:
                                            stage = 'dimension_unknown'
                                        else:
                                            label = (facts.get(key) or {}).get('label') if key != 'answer' else None
                                            tier = docs.tier(float(u['v'][1]), label, shas) if label else 4
                                            stage = ('registered_below_threshold_ungrounded' if tier == 3 else
                                                     'registered_below_threshold_grounded')
                            if best is None or RANK[stage] > RANK[best]:
                                best = stage
            if best is None:
                best = 'extraction_no_typed_slot_bound'
        cat[best] += 1
        d_lo = {d: float(st[d][0][rid]) for d in BK.DIMS if d in st and not np.isnan(st[d][0][rid])}
        out_rows.append({'trace_id': tid, 'lep': c['lep'], 'category': best, 'fired': sorted(fired),
                         'known_dims': sorted(known), 'stat_lo': d_lo,
                         'p_lo': {d: float(cal.p_lo[d][rid]) for d in d_lo},
                         'alpha_d': {d: float(dec['alpha'][d][rid]) for d in d_lo}, 'campaign': r['campaign']})
    # transitions against the baselines
    rb = EV.load_bank('repro')
    base = {}
    a25 = {d: 0.025 for d in BK.DIMS}
    for nm, spx, cc in (('F', E5.repro_specs('F'), {'mode': 'marginal', 'alpha': a25, 'cal': 'crossfit'}),
                        ('R5', E5.repro_specs('R5'), {'mode': 'marginal', 'alpha': a25}),
                        ('R5g', E5.repro_specs('R5g'), {'mode': 'marginal', 'alpha': a25})):
        _, _, d2 = E5.decide_specs(rb, rows, spx, cc)
        base[nm] = d2['union']
    A = {}
    for line in gzip.open(paths.FABLE_SCR / 'orig_out' / 'calls.jsonl.gz', 'rt'):
        x = json.loads(line)
        A[x['trace_id']] = x['A']['u']
    trans = collections.Counter()
    for x in out_rows:
        rid = F.rid_of[x['trace_id']]
        fin = dec['union'][rid] == CB.POS
        for nm, u in base.items():
            trans[f'{nm}:{"pos" if u[rid] == CB.POS else "not"}->FINAL:{"pos" if fin else "not"}'] += 1
        trans[f'V44:{"pos" if A.get(x["trace_id"]) else "not"}->FINAL:{"pos" if fin else "not"}'] += 1
    by_lep = collections.defaultdict(collections.Counter)
    for x in out_rows:
        by_lep[x['lep']][x['category']] += 1
    res = {'categories': {k: cat.get(k, 0) for k in ORDER + ['not_in_frame']}, 'n': len(ctl['ids']),
           'by_lep': {k: dict(v) for k, v in by_lep.items()}, 'transitions': dict(trans), 'candidates': out_rows}
    paths.jdump(res, 'residuals.json')
    print(json.dumps({k: v for k, v in res.items() if k != 'candidates'}, indent=1))


if __name__ == '__main__':
    main()
