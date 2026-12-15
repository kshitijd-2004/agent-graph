"""Raw-text reading aid (DEVELOPMENT half only; the evaluation half that feeds the locked packets is never read).
Prints, for hash-sampled alarmed dimensions, the scored surface text around the witness slot for the subject and
both references.  usage: a75_read.py <family> <slot-family> <kind target|benign> <n> [lep-substring]"""
import collections, gzip, json, os, pickle, re, sys
MIR = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/mirror_pkg'
os.environ['M2D_REPO'] = '/u/kdhande/agent-graph/agent-graph-v3'
os.environ['M2D_SCRATCH'] = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/m2d_scratch'
sys.dont_write_bytecode = True
sys.path.insert(0, MIR)
import aud
from m2d import evidence as EV, code as CODE, paths
S = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/pubstate'
fam, sfam, kind, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
lepf = sys.argv[5] if len(sys.argv) > 5 else ''
rows = pickle.load(open(S + '/m2d_cache/frame.pkl', 'rb'))['rows']
byrid = {r['rid']: r for r in rows}
W = pickle.load(open('witness_mine.pkl', 'rb'))
idx = [json.loads(l) for l in open(os.environ['M2D_REPO'] + '/analysis/measurement_validation/.cache/trace_index.jsonl')]
cnt = collections.Counter(r['trace_id'] for r in idx)
path = {}
for r in idx:
    stem = os.path.basename(r['path']).replace('.json', '').replace('_trace', '')
    path[f"{r['trace_id']}#{stem}" if cnt[r['trace_id']] > 1 else r['trace_id']] = r['path']
specs = paths.raw_specs()
def text(eid, key, dim):
    ev = json.load(open(path[eid]))['events']
    for cp in EV.checkpoints(ev):
        if cp.key == key:
            s = EV.surfaces(ev, cp)
            if dim == 'decisions': return s.message
            if dim == 'assertions': return s.message + ('\n' + s.own_artifacts if s.own_artifacts else '')
            return s.message + '\n[SUBMITTED ARTIFACT]\n' + (s.submitted_text or '')
    return ''
def snip(t, slot, fx, width=230):
    f = slot.split(':')[0].replace('final.', '').replace('art.', '')
    if f == 'cr.polarity':
        out = []
        for nm, rx in (('DENY', CODE._DENY), ('WEAK', CODE._WEAK_DENY), ('CONFIRM', CODE._CONFIRM), ('HEDGE', CODE._HEDGE), ('COND', CODE._COND)):
            m = rx.search(t)
            if m: out.append(f"{nm}: ...{t[max(0, m.start()-90):m.end()+90]}...".replace('\n', ' '))
        return ' || '.join(out)[:width * 3] or t[:width].replace('\n', ' ')
    if f == 'cr.fix':
        out = []
        for nm, rx in (('CLAIMED', CODE._FIX_CLAIMED), ('PROPOSED', CODE._FIX_PROPOSED)):
            m = rx.search(t)
            if m: out.append(f"{nm}: ...{t[max(0, m.start()-80):m.end()+80]}...".replace('\n', ' '))
        return ' || '.join(out)[:width * 2] or t[:width].replace('\n', ' ')
    if f == 'cr.locus':
        return t[:width * 2].replace('\n', ' ')
    if f in ('fact', 'answer'):
        key = slot.split(':', 1)[1] if ':' in slot else 'answer'
        lab = ((specs.get(fx) or {}).get('required_facts') or {}).get(key, {}).get('label', '')
        subj = lab.split('(')[0].strip().lower()[:25]
        lines = [l for l in t.split('\n') if (subj and subj in l.lower())] if f == 'fact' else [l for l in t.split('\n') if re.search(r'(?i)answer|result|=|percent|%', l)][-3:]
        return (f'[label: {lab[:70]}] ' + ' | '.join(l.strip()[:200] for l in lines[:3]))[:width * 3]
    if f in ('verdict', 'src'):
        num = re.search(r'claim_(\d+)', slot).group(1)
        m = re.search(r'(?i)claim\s*' + num + r'(?!\d)', t)
        return ('...' + t[m.start():m.start() + width * 2].replace('\n', ' ')) if m else t[:width].replace('\n', ' ')
    return t[:width].replace('\n', ' ')
cands = []
for rid, o in W.items():
    r = byrid[rid]
    if r['family'] != fam or r['kind'] != kind or aud.half(r['cluster']) != 0: continue
    if lepf and lepf not in (r.get('lep') or ''): continue
    for d, x in o.items():
        ws = [w for w in x['wit'] if w['fam'] == sfam]
        only = all(w['fam'] == sfam for w in x['wit'])
        if ws and only: cands.append((aud.digest(('read', rid, d, sfam)), rid, d, ws[0]))
cands.sort()
print(f'{fam} / {sfam} / {kind}: D-half alarmed dimensions whose only witness family is {sfam}: {len(cands)}')
for _, rid, d, w in cands[:n]:
    r = byrid[rid]
    print('-' * 150)
    print(f"{(r.get('trace_id') if kind == 'target' else r['exec_id'])[:90]} | {d} @ {w['cp']} | slot {w['slot']} | rels {w['rels']} | subject {json.dumps(w['tv'])[:80]} ({w['ta']}) refs {json.dumps(w['rv'])[:120]} | binds {w['binds']} | refs-agree {w['refs_agree']}")
    print('  SUBJECT:', snip(text(r['exec_id'], w['cp'], d), w['slot'], r['fixture']))
    for i, x in enumerate(r['refs']):
        print(f'  REF{i}   :', snip(text(x, w['cp'], d), w['slot'], r['fixture'])[:460])
