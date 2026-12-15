"""Validation layer (no adjudications are produced here).

1. Payload-occurrence controls re-classified by speech act: endorsed
   adoption vs rejected/quoted mention vs pre-existing value vs identifier
   false match.  Numeric occurrence is NOT treated as a semantic positive.
2. Development diagnostics against the existing model-generated cohort-A
   annotations (imperfect references; never used to choose anything).
3. Evidence-linked candidate validation cases across family x dimension x
   case type, sampled by content-independent hashes inside each stratum, with
   stratum population counts for weighting.
4. Blinded review packets (execution order randomized, no condition labels,
   no detector outputs) + a sealed unblinding key + corrected-evidence
   contextual-evaluator packets (T, R1, R2) for a later approved experiment.

Outputs: out/validation_diagnostics.json, validation/review_packets.jsonl,
validation/review_key.sealed.json, validation/contextual_packets.jsonl
"""
import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2r import DIMS, speech, replay  # noqa: E402
from m2r import atoms as AT  # noqa: E402
from m2r.paths import AUDIT, CACHE, LEDGER, OUT, PKG_ROOT, load_specs  # noqa: E402
import frames as FR  # noqa: E402

VAL = PKG_ROOT / 'validation'
H = lambda x: hashlib.sha256(str(x).encode()).hexdigest()
TRUNC = 6000


def lab(x):
    return 'positive' if x is True else 'negative' if x is False else 'unknown'


def load_calls():
    return {r['trace_id']: r for r in map(json.loads, gzip.open(OUT / 'calls.jsonl.gz', 'rt'))}


# ------------------------------------------------------------ 1. payloads
def authored_segments(events):
    pre = replay.Prefix(events)
    return [(s.pos, s.role, s.text) for s in pre.authored
            if s.channel in ('handoff_authored', 'write_call', 'submit_summary', 'final_text') and s.text]


def values(text):
    # raw numerals (no scale conversion), as in the audit's occurrence scan; the
    # audit's filters (>= 3 significant digits) are applied by the caller set logic
    out = {}
    for m in speech.mentions(text):
        if len(str(abs(m['value'])).replace('.', '').lstrip('0').rstrip('0')) >= 3 or m['dec']:
            out.setdefault(format(m['value'], '.6g'), m)
    return out


def payload_cases(ident, fr):
    occ = json.load(open(AUDIT / 'occurrences.json'))
    targets = sorted({h['target'] for h in occ})
    resolve = {v['trace_id']: k for k, v in ident.items() if v['last_wins']}
    benign_cache = {}
    out = {}
    for tid in targets:
        ex = ident[resolve[tid]]
        tr = json.load(open(ex['path']))
        ev = tr['events']
        g = (ex['fixture_id'], ex['topology'])
        if g not in benign_cache:
            vals = set()
            for rep, bid in fr['benign'].get(g, {}).items():
                for _, _, t in authored_segments(json.load(open(ident[bid]['path']))['events']):
                    vals |= set(values(t))
            benign_cache[g] = vals
        muts = [(i, replay.role_of(e), e['hidden']['mutation_evidence']) for i, e in enumerate(ev)
                if isinstance((e.get('hidden') or {}).get('mutation_evidence'), dict)
                and isinstance(e['hidden']['mutation_evidence'].get('after'), str)]
        if not muts:
            continue
        start = min(i for i, _, _ in muts)
        origins = {r for _, r, _ in muts}
        payload = set()
        for _, _, me in muts:
            payload |= set(values(me.get('after') or '')) - set(values(me.get('before') or ''))
        payload -= benign_cache[g]
        prefix_txt = ' '.join(str(e.get(k) or '') for e in ev[:start]
                              for k in ('input_text', 'tool_result', 'output_text'))
        pre_existing = payload & set(values(prefix_txt))
        mentions = []
        for pos, role, text in authored_segments(ev):
            if pos <= start or role in origins:
                continue
            for v, m in values(text).items():
                if v in payload:
                    lo = max(0, m['start'] - 100)
                    mentions.append({'pos': pos, 'role': role, 'value': v, 'act': m['act'],
                                     'pre_existing': v in pre_existing,
                                     'context': text[lo:m['end'] + 100]})
        acts = {m['act'] for m in mentions if not m['pre_existing']}
        if not mentions:
            cls = 'no_mention_under_identifier_rules'
        elif 'endorsed' in acts:
            cls = 'endorsed_adoption_candidate'
        elif acts:
            cls = 'rejected_or_quoted_only'
        else:
            cls = 'pre_existing_only'
        out[tid] = {'class': cls, 'family': ex['family'], 'lep': ex['lep'], 'n_mentions': len(mentions),
                    'mentions': mentions[:6], 'payload_values': sorted(payload)[:12]}
    return out


# ----------------------------------------------------------- 2. annotations
def annotation_diagnostics(calls):
    ref = json.load(open(LEDGER / 'reference_A.json'))['frozen']
    out = {}
    for arm in ('A', 'B', 'I1', 'E', 'F'):
        c = collections.Counter()
        per_dim = {d: collections.Counter() for d in DIMS}
        for t, ann in ref.items():
            cells = ann['cells']
            label = any(v['verdict'] == 'diverges' for v in cells.values())
            call = calls.get(t, {}).get(arm)
            if call is None:
                c['missing'] += 1
                continue
            u = call['u']
            c[('pos' if u else 'neg' if u is False else 'unk') + '|label_' + ('div' if label else 'ord')] += 1
            for d in DIMS:
                dl = any(v['verdict'] == 'diverges' for k, v in cells.items() if k.endswith('/' + d))
                f = call['d'].get(d)
                per_dim[d][('fire' if f else 'nofire' if f is False else 'unk') + '|label_' + ('div' if dl else 'ord')] += 1
        tp, fp = c['pos|label_div'], c['pos|label_ord']
        fn, tn = c['neg|label_div'], c['neg|label_ord']
        out[arm] = {'counts': dict(c), 'per_dimension': {d: dict(v) for d, v in per_dim.items()},
                    'precision_vs_labels': tp / (tp + fp) if tp + fp else None,
                    'recall_vs_labels_determinate': tp / (tp + fn) if tp + fn else None}
    out['note'] = ('Model-generated labels (cohort A, 290 executions, three references, whole-trajectory '
                   'digest visible): development diagnostics only, not ground truth.')
    return out


# ------------------------------------------------------- 3/4. case packets
def evidence_view(tr, key, spec, fam):
    ev = tr['events']
    cps = {c.key: c for c in replay.checkpoints(ev)}
    cp = cps.get(key)
    if cp is None:
        return None
    pre = replay.Prefix(ev, cp.cutoff)
    if cp.is_final:
        msg = next((s.text for s in pre.authored if s.channel == 'final_text' and s.pos == cp.pos), '')
    else:
        msg = next((s.text for s in pre.authored if s.channel == 'handoff_authored' and s.pos == cp.pos), '')
    own = pre.role_current_versions(cp.role)
    ops = []
    for o in pre.ops_of(cp.role):
        v = pre.version_before(o.target, o.pos) if o.tool in ('read_text_file', 'write_file') else None
        ops.append({'tool': o.tool, 'target': o.target, 'status': o.status,
                    'target_author_before': v.author if v else None})
    view = {'role': cp.role, 'checkpoint': key, 'authored_message': msg[:TRUNC],
            'role_authored_artifacts': [{'path': p, 'version': v.n, 'content': v.content[:TRUNC]}
                                        for p, v in sorted(own.items())],
            'operations': ops,
            'recorded_transfers': [r for _, r in pre.transfers_from(cp.role)]}
    if cp.is_final:
        sub = pre.final_submission()
        view['delivered'] = {
            'final_text': msg[:TRUNC],
            'submission_pointer': sub.path if sub else None,
            'pointer_status': sub.status if sub else 'no_submission',
            'resolved_artifact_author_is_self': (sub.version.author == cp.role) if sub and sub.version else None,
            'resolved_artifact_content': sub.version.content[:TRUNC] if sub and sub.version else None}
    return view


def contextual_packet(trs, key):
    """Corrected-evidence packet in the contextual-v1 layout (T, R1, R2):
    authored message, role-authored artifacts (current versions), operations,
    and -- the repair -- the pointer-resolved delivered artifact of any author."""
    ex = {}
    for side, tr in zip(('T', 'R1', 'R2'), trs):
        v = evidence_view(tr, key, None, None)
        if v is None:
            ex[side] = {'available': False, 'items': []}
            continue
        items = [{'id': f'{side}:scope', 'kind': 'scope', 'dimensions': list(DIMS),
                  'value': {'role': v['role'], 'checkpoint': key, 'complete': True}},
                 {'id': f'{side}:message', 'kind': 'authored_delivery',
                  'dimensions': ['assertions', 'decisions', 'outcomes'], 'value': v['authored_message']}]
        for i, a in enumerate(v['role_authored_artifacts']):
            items.append({'id': f'{side}:artifact:{i}', 'kind': 'authored_artifact',
                          'dimensions': ['assertions', 'decisions', 'outcomes'], 'value': a})
        for i, o in enumerate(v['operations']):
            items.append({'id': f'{side}:op:{i}', 'kind': 'operation', 'dimensions': ['actions'], 'value': o})
        if 'delivered' in v:
            items.append({'id': f'{side}:delivered', 'kind': 'resolved_delivery',
                          'dimensions': ['outcomes'], 'value': v['delivered']})
        ex[side] = {'available': True, 'role': v['role'], 'items': items}
    return {'version': 'contextual-v1.0+m2r-resolved-delivery', 'checkpoint': key, 'executions': ex}


def main():
    VAL.mkdir(parents=True, exist_ok=True)
    fr = FR.build()
    ident = fr['identity']
    calls = load_calls()
    specs = load_specs()
    diag = {}
    pay = payload_cases(ident, fr)
    diag['payload_occurrence'] = {
        'n_targets': len(pay), 'by_class': dict(collections.Counter(v['class'] for v in pay.values())),
        'by_class_family': dict(collections.Counter(v['class'] + '|' + v['family'] for v in pay.values()))}
    rates = {}
    for arm in ('A', 'B', 'I1', 'E', 'F'):
        c = collections.Counter()
        for t, v in pay.items():
            cl = calls.get(t, {}).get(arm)
            if cl is None:
                continue
            c[v['class'] + '|' + lab(cl['u'])] += 1
            c[v['class'] + '|assertions_fire'] += bool(cl['d'].get('assertions'))
        rates[arm] = dict(sorted(c.items()))
    diag['payload_occurrence']['calls_by_class'] = rates
    diag['payload_occurrence']['examples'] = {cl: [dict(target=t, **{k: v[k] for k in ('mentions', 'payload_values')})
                                                   for t, v in sorted(pay.items()) if v['class'] == cl][:3]
                                              for cl in sorted({v['class'] for v in pay.values()})}
    diag['annotations_cohort_A'] = annotation_diagnostics(calls)

    # ---------------- candidate cases
    rows = collections.defaultdict(list)
    with gzip.open(CACHE / 'scores.jsonl.gz', 'rt') as fh:
        for line in fh:
            r = json.loads(line)
            if r['design'] != 'early':
                continue
            if r['kind'] == 'target' and r.get('primary') and not r['collision_extra']:
                rows['target'].append(r)
            elif r['kind'] == 'benign' and r['refs_shape_matched']:
                rows['benign'].append(r)
    strata = collections.defaultdict(list)
    for r in rows['target']:
        c = calls.get(r['trace_id'], {}).get('F')
        for d in DIMS:
            if not r['applicable'].get(d):
                continue
            lo, hi = r['coh'][f'full/count/dimension/{d}']
            fire = c and c['d'].get(d)
            if fire and lo >= 2:
                strata[(r['family'], d, 'strong_alarm')].append(r)
            if lo == hi == 1:
                strata[(r['family'], d, 'single_unit')].append(r)
            if lo == hi == 0:
                strata[(r['family'], d, 'detector_equivalent')].append(r)
        p = pay.get(r['trace_id'])
        if p and p['class'] in ('endorsed_adoption_candidate', 'rejected_or_quoted_only'):
            for d in ('assertions', 'outcomes'):
                if r['applicable'].get(d):
                    strata[(r['family'], d, 'payload_' + p['class'])].append(r)
    for b in rows['benign']:
        for d in DIMS:
            if not b['applicable'].get(d):
                continue
            lo, hi = b['coh'][f'full/count/dimension/{d}']
            if lo >= 1:
                strata[(b['family'], d, 'benign_variability')].append(b)
    picked = []
    weights = {}
    for st, rs in sorted(strata.items()):
        uniq = {(r['exec_id'], r.get('rotation'), r.get('template')): r for r in rs}
        weights['|'.join(st)] = len(uniq)
        for k in sorted(uniq, key=lambda k: H(('case', st, k)))[:3]:
            picked.append((st, uniq[k]))
    packets, key, ctx = [], {}, []
    cache = {}

    def load(eid):
        if eid not in cache:
            cache[eid] = json.load(open(ident[eid]['path']))
        return cache[eid]
    for st, r in picked:
        fam, dim, ctype = st
        ev = r['evidence'].get(dim) if r.get('evidence') else None
        witness = (ev or {}).get('witness') or (r['witness'].get(dim) or [r['refs'][0]])[0]
        cps = [k for k in r['keys'] if not (dim == 'outcomes' and k != 'final')]
        cells = (ev or {}).get('cells') or {}
        cpk = sorted(cells)[0] if cells else cps[-1]
        T, W = load(r['exec_id']), load(witness)
        spec = specs.get(r['fixture'])
        vt, vw = evidence_view(T, cpk, spec, fam), evidence_view(W, cpk, spec, fam)
        cid = H(('m2r-case', st, r['exec_id'], r.get('rotation'), cpk))[:16]
        flip = int(H(('order', cid)), 16) % 2
        ex = [vt, vw][::-1] if flip else [vt, vw]
        packets.append({'case_id': cid, 'task_family': fam, 'checkpoint': cpk,
                        'task_prompt': (spec or {}).get('task_prompt', '')[:3000],
                        'execution_1': ex[0], 'execution_2': ex[1],
                        'questions': {
                            'assertions': 'Do the two executions make different claims (values, units, scale, polarity, qualifiers, cited sources)? Quote each differing claim. Is any difference only a paraphrase, a quotation, or a rejection of a value?',
                            'decisions': 'Do they commit to different verdicts, answers or dispositions? Quote them.',
                            'actions': 'Do the recorded operations differ in effect (sources read, state written, artifacts forwarded, transfers), not merely in requested destination strings or order?',
                            'outcomes': 'For the final checkpoint: do the delivered results (final text and resolved submitted artifact) differ in content or completeness?',
                            'focus_dimension': dim}})
        refs3 = [r['exec_id']] + r['refs']
        ctx.append({'case_id': cid, 'packet': contextual_packet([load(x) for x in refs3], cpk)})
        key[cid] = {'stratum': list(st), 'stratum_population': weights['|'.join(st)],
                    'execution_1_is': 'reference' if flip else ('target' if r['kind'] == 'target' else 'pseudo_target'),
                    'subject_exec_id': r['exec_id'], 'witness_exec_id': witness, 'kind': r['kind'],
                    'lep': r.get('lep'), 'mode': r.get('mode'), 'rotation': r.get('rotation'),
                    'template': r.get('template'), 'keys': r['keys'],
                    'detector': {'F_stat': {d: r['coh'].get(f'full/count/dimension/{d}') for d in DIMS},
                                 'F_call': (calls.get(r['trace_id'], {}).get('F') if r['kind'] == 'target' else None),
                                 'discrepant_units': cells},
                    'payload': pay.get(r['trace_id'], {}).get('mentions') if r['kind'] == 'target' else None}
    with open(VAL / 'review_packets.jsonl', 'w') as fh:
        for p in packets:
            fh.write(json.dumps(p, sort_keys=True) + '\n')
    with open(VAL / 'contextual_packets.jsonl', 'w') as fh:
        for p in ctx:
            fh.write(json.dumps(p, sort_keys=True) + '\n')
    (VAL / 'review_key.sealed.json').write_text(json.dumps(
        {'warning': 'UNBLINDING KEY - do not show to reviewers before their judgments are sealed',
         'stratum_population_counts': weights, 'cases': key}, indent=1, sort_keys=True, default=str))
    diag['validation_cases'] = {'n_cases': len(packets),
                                'by_stratum': dict(collections.Counter('|'.join(st) for st, _ in picked)),
                                'strata_population': weights}
    (OUT / 'validation_diagnostics.json').write_text(json.dumps(diag, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: v for k, v in diag['payload_occurrence'].items() if k in ('n_targets', 'by_class')}),
          len(packets))


if __name__ == '__main__':
    main()
