"""Independent reconstruction of the final candidate's per-row, per-dimension evidence tables from the
typed units.  No m2d.bank / m2d.relations / m2d.design / m2d.calib code is imported: relations, slot
groups, cell rules, grounding ("absent" tier) and aggregation are re-implemented from the documented
definitions.  Output: one compact record per frame row with, per dimension and scored checkpoint,

  ref cells   [known, C, P, na]         C = counted contradictions (value >= 2% or categorical / speech act)
                                        P = presence differences (novel + omit), na = unavailable slots
  joint cell  [known, J, G, naj, Jany]  J = slots contradicting BOTH references (counted), G = endorsed fact
                                        values contradicting both references and absent from every
                                        reference-read document, naj = slots unavailable vs either reference
  actions     ref cells [known, A], joint [known, JA]   (typed action slots, any discrepancy)

usage: a20_stat.py <cache_dir with units.jsonl.gz, docs.jsonl.gz, frame.pkl> <out.pkl> [nproc]
"""
import collections, gzip, json, math, os, pickle, re, sys
from multiprocessing import Pool
REPO = '/u/kdhande/agent-graph/agent-graph-v3'
SPECROOT = f'{REPO}/analysis/bnd_v41_cw_swe200_provisional/specroot'
DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
AGREE, SILENT, NA, NOVEL, OMIT, CV, CA = 'agree', 'silent', 'na', 'novel', 'omit', 'cv', 'ca'
TYPED_FAMS = {'fact', 'answer', 'verdict', 'src', 'cr.polarity', 'cr.locus', 'cr.fix'}       # "nopres" slot groups
ACTION_SLOTS = {'ax.sources', 'ax.upstream', 'ax.route', 'ax.request', 'ax.forward', 'ax.writes', 'ax.overwrite',
                'ax.codewrite', 'ax.claimfx'}

def slot_family(slot):
    core = slot
    for pre in ('final.', 'art.'):
        if slot.startswith(pre):
            core = slot[len(pre):]
            break
    return core.split(':', 1)[0] if ':' in core else core

def state(u):
    return 'ns' if not u else u['s']

def endorsed(u):
    return u.get('a', 'endorsed') == 'endorsed'

def relation(u, v):
    """(relation, relative-difference class) -- class: None for non-numeric; 'lt0.5', 'lt2', 'lt10', 'ge10'."""
    su, sv = state(u), state(v)
    if su == 'na' or sv == 'na':
        return NA, None
    if su == 'ns' and sv == 'ns':
        return SILENT, None
    if su == 'obs' and sv == 'ns':
        return NOVEL, None
    if su == 'ns' and sv == 'obs':
        return OMIT, None
    a, b = u['v'], v['v']
    if a[0] != b[0]:
        return CV, None
    kind = a[0]
    if kind == 'N':
        va, vb = float(a[1]), float(b[1])
        ta = float(a[2]) if len(a) > 2 and a[2] is not None else 0.0
        tb = float(b[2]) if len(b) > 2 and b[2] is not None else 0.0
        if abs(va - vb) > max(ta, tb) + 1e-9 * max(1.0, abs(va), abs(vb)):
            den = max(abs(va), abs(vb))
            d = abs(va - vb) / den if den else 0.0
            return CV, ('lt0.5' if d < 0.005 else 'lt2' if d < 0.02 else 'lt10' if d < 0.10 else 'ge10')
        same = True
    elif kind == 'S':
        same = sorted(map(str, a[1])) == sorted(map(str, b[1]))
    elif kind == 'O':
        same = bool(set(a[1]) & set(b[1]))
    elif kind == 'L':                      # locus, overlap mode
        pa, sa, xa = a[1], set(a[2]), set(a[3])
        pb, sb, xb = b[1], set(b[2]), set(b[3])
        same = (pa == pb) if (not sa or not sb) else bool(sa & sb)
        if same and ((pb and pb in xa) or (pa and pa in xb)):
            return CA, None
    else:
        same = a[1] == b[1]
    if not same:
        return CV, None
    if endorsed(u) != endorsed(v):
        return CA, None
    return AGREE, None

def counted(rel, cls):
    """contradiction counted by the primary statistic: speech-act, categorical, or numeric >= 2%"""
    return rel == CA or (rel == CV and cls in (None, 'lt10', 'ge10'))

_NUM = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')
def mant(v):
    v = abs(float(v))
    return '0' if v == 0 else ('%.4e' % v).split('e')[0].replace('.', '')
DOCM = {}
def doc_mants(sha):
    if sha not in DOCM:
        t = DOCS.get(sha)
        if t is None:
            DOCM[sha] = None
        else:
            s = set()
            for m in _NUM.finditer(t):
                try: s.add(mant(float(m.group().replace(',', ''))))
                except ValueError: pass
            DOCM[sha] = s
    return DOCM[sha]

def umap(rec, key, dim):
    if rec is None or rec.get('error'):
        return None
    cp = rec['checkpoints'].get(key)
    return None if cp is None else cp['units'].get(dim)

def row_tables(row, recs, labels):
    T = recs.get(row['exec_id'])
    R = [recs.get(x) for x in row['refs']]
    ref_docs = None
    out = {}
    for dim in DIMS:
        if not (row.get('applicable') or {}).get(dim):
            continue
        keys = [k for k in row['keys'] if not (dim == 'outcomes' and k != 'final')]
        want = (lambda s: s in ACTION_SLOTS) if dim == 'actions' else (lambda s: slot_family(s) in TYPED_FAMS)
        tab = {}
        for key in keys:
            U = umap(T, key, dim)
            V = [umap(r, key, dim) for r in R]
            cells = []
            rels = [None, None]
            for k in (0, 1):
                miss = U is None or V[k] is None or '<message>' in U or '<message>' in V[k]
                if miss:
                    cells.append([0, 0, 0, 0]); continue
                rr = {s: relation(U.get(s), V[k].get(s)) for s in (set(U) | set(V[k])) if want(s)}
                rels[k] = rr
                known = any(r != NA for r, _ in rr.values())
                if dim == 'actions':
                    c = sum(1 for r, _ in rr.values() if r in (CV, CA, NOVEL, OMIT)); p = 0
                else:
                    c = sum(1 for r, cls in rr.values() if counted(r, cls))
                    p = sum(1 for r, _ in rr.values() if r in (NOVEL, OMIT))
                cells.append([int(known), c, p, sum(1 for r, _ in rr.values() if r == NA)])
            jmiss = rels[0] is None or rels[1] is None
            if jmiss:
                joint = [0, 0, 0, 0, 0]
            else:
                slots = set(rels[0]) | set(rels[1])
                g = lambda k, s: rels[k].get(s) or relation(U.get(s), V[k].get(s))
                J = G = naj = kn = Jany = 0
                for s in slots:
                    (r0, c0), (r1, c1) = g(0, s), g(1, s)
                    if r0 != NA and r1 != NA:
                        kn = 1
                    else:
                        naj += 1
                    if dim == 'actions':
                        J += (r0 in (CV, CA, NOVEL, OMIT) and r1 in (CV, CA, NOVEL, OMIT))
                        continue
                    if r0 in (CV, CA) and r1 in (CV, CA):
                        Jany += 1
                        J += counted(r0, c0) and counted(r1, c1)
                    if r0 == CV and r1 == CV and slot_family(s) == 'fact':
                        u = U.get(s)
                        if u and u['s'] == 'obs' and endorsed(u) and u['v'][0] == 'N':
                            lab = labels.get(s.split(':', 1)[1])
                            if lab:
                                if ref_docs is None:
                                    shas = {d[1] for r in R for d in ((r or {}).get('src_docs') or [])}
                                    ref_docs = [m for m in (doc_mants(x) for x in sorted(shas)) if m is not None]
                                if ref_docs and not any(mant(u['v'][1]) in d for d in ref_docs):
                                    G += 1
                joint = [kn, J, G, naj, Jany]
            tab[key] = [cells[0], cells[1], joint]
        out[dim] = tab
    return out

def work(item):
    group, rows, recs = item
    fx = group.split('__')[0]
    labels = {}
    p = f'{SPECROOT}/{fx}/manifest.json'
    if os.path.isfile(p):
        try:
            for k, md in (json.load(open(p)).get('required_facts') or {}).items():
                if isinstance(md, dict) and md.get('label'):
                    labels[k] = md['label']
        except Exception:
            pass
    return [(r['rid'], row_tables(r, recs, labels)) for r in rows]

DOCS = {}
def main():
    global DOCS
    cache, outp = sys.argv[1], sys.argv[2]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    rows = pickle.load(open(f'{cache}/frame.pkl', 'rb'))['rows']
    by = collections.defaultdict(list)
    for r in rows:
        by[r['fixture'] + '__' + r['topology']].append(r)
    with gzip.open(f'{cache}/docs.jsonl.gz', 'rt') as fh:
        for line in fh:
            d = json.loads(line); DOCS[d['sha']] = d['text']
    def items():
        with gzip.open(f'{cache}/units.jsonl.gz', 'rt') as fh:
            for line in fh:
                g = json.loads(line)
                if g['group'] in by:
                    recs = g['records']
                    for rec in recs.values():
                        for cp in rec.get('checkpoints', {}).values():
                            cp.pop('ev', None)
                    yield g['group'], by[g['group']], recs
    res = {}
    with Pool(nproc) as pool:
        for part in pool.imap_unordered(work, items(), chunksize=4):
            res.update(part)
    pickle.dump(res, open(outp, 'wb'))
    print('rows with tables', len(res), 'of', len(rows))
if __name__ == '__main__':
    main()
