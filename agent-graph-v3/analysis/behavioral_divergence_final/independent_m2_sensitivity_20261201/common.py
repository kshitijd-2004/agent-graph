"""Shared infrastructure for the independent M2 sensitivity investigation.

Nothing here writes outside this directory's ``out/`` and the scratch cache
(``$INV_SCRATCH``).  The repaired pipeline (``m2_evidence_repair_20261201``) is
imported READ-ONLY: its ``paths.OUT`` and cache are redirected to scratch
before any of its experiment modules is imported, and bytecode writing is
disabled, so not a single byte of that package (or of any frozen artifact)
changes.

Two layers:

* loaders for the regenerated unit cache and for the comparison-row frame
  (targets, benign pseudo-targets, references, checkpoint keys, templates,
  clusters) of the repaired pipeline's ``early`` design -- every experiment in
  this investigation runs on that identical frame;
* an independent re-implementation of the pairwise comparison, the coherent
  statistic and the template-pool cross-fit conformal calibration
  (``Engine``).  ``s1_verify.py`` proves that with the original units and the
  ``count`` statistic the engine reproduces the published F calls exactly;
  every later experiment changes one component of this engine.
"""
from __future__ import annotations

import bisect
import collections
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
REPO = FINAL.parents[1]
PKG = FINAL / 'm2_evidence_repair_20261201'
AUDIT = FINAL / 'independent_m2_audit_20261201'
INVESTIGATION = FINAL / 'm2_root_cause_investigation_20261130'
OUT = HERE / 'out'
SCRATCH = Path(os.environ.get(
    'INV_SCRATCH',
    '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/'
    'd90be69a-90a1-495d-9686-2a083a7ec3bf/scratchpad'))
M2R_CACHE = SCRATCH / 'm2r_cache'          # regenerated units / scores of the repaired pipeline
ORIG_OUT = SCRATCH / 'orig_out'            # regenerated out/ of the repaired pipeline
INV_CACHE = SCRATCH / 'inv_cache'          # this investigation's large intermediates

DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
INF = math.inf
ALPHA = 0.025
MIN_UNITS = 39

sys.dont_write_bytecode = True


def original():
    """Import the repaired pipeline read-only (outputs redirected to scratch)."""
    os.environ['M2R_CACHE'] = str(M2R_CACHE)
    for p in (str(PKG), str(PKG / 'experiments')):
        if p not in sys.path:
            sys.path.insert(0, p)
    from m2r import paths
    assert Path(paths.CACHE) == M2R_CACHE, (paths.CACHE, M2R_CACHE)
    paths.OUT = ORIG_OUT
    import m2r
    return m2r


def jdump(obj, name):
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    return p


def digest(x) -> int:
    return int(hashlib.sha256(str(x).encode()).hexdigest(), 16)


def hhex(x) -> str:
    return hashlib.sha256(str(x).encode()).hexdigest()


# ------------------------------------------------------------------ loaders
def iter_groups():
    with gzip.open(M2R_CACHE / 'units.jsonl.gz', 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            yield g['group'], g['records']


def load_units(keep_evidence=False):
    """exec_id -> record (checkpoints -> units) for every physical execution."""
    out = {}
    for _, recs in iter_groups():
        for eid, r in recs.items():
            if not keep_evidence:
                for cp in r['checkpoints'].values():
                    cp.pop('evidence', None)
            out[eid] = r
    return out


_FRAME_FIELDS = ('trace_id', 'exec_id', 'fixture', 'topology', 'family', 'mode', 'lep', 'cluster', 'kind',
                 'design', 'subset', 'primary', 'refs', 'keys', 'template', 'rotation', 'applicable',
                 'refs_shape_matched', 'target_shape_matched', 'collision_extra', 'origin_roles_prefix',
                 'origin_roles', 'target_meta', 'ref_meta', 'eligible_keys')


def load_frame(design='early', with_scores=()):
    """Comparison rows of the repaired pipeline (metadata only, plus selected
    ``coh`` score tags when requested).  Returns {'target': [...], 'benign': [...]}."""
    rows = {'target': [], 'benign': []}
    with gzip.open(M2R_CACHE / 'scores.jsonl.gz', 'rt') as fh:
        for line in fh:
            if f'"design": "{design}"' not in line:
                continue
            r = json.loads(line)
            row = {k: r[k] for k in _FRAME_FIELDS if k in r}
            if with_scores:
                row['coh'] = {t + '/' + d: r['coh'].get(t + '/' + d) for t in with_scores for d in DIMS
                              if (t + '/' + d) in r['coh']}
                row['witness'] = r.get('witness')
                row['evidence'] = r.get('evidence')
                row['perref'] = r.get('perref')
            rows[r['kind']].append(row)
    return rows


def primary_targets(frame):
    """One row per logical target: the primary early reference pair, colliding
    second physical executions excluded (exactly the F frame)."""
    return [r for r in frame['target'] if r.get('primary') and not r.get('collision_extra')]


def load_calls():
    return {r['trace_id']: r for r in map(json.loads, gzip.open(ORIG_OUT / 'calls.jsonl.gz', 'rt'))}


# ------------------------------------------------------- pairwise comparison
def slot_family(slot: str) -> str:
    s = slot
    for pre in ('final.', 'art.'):
        if s.startswith(pre):
            return pre + slot_family(s[len(pre):])
    return s.split(':', 1)[0] if ':' in s else s


def num_equal(a, b) -> bool:
    va, vb = float(a[1]), float(b[1])
    ta = float(a[2]) if len(a) > 2 and a[2] is not None else 0.0
    tb = float(b[2]) if len(b) > 2 and b[2] is not None else 0.0
    return abs(va - vb) <= max(ta, tb) + 1e-9 * max(1.0, abs(va), abs(vb))


def value_equal(a, b) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == 'N':
        return num_equal(a, b)
    if a[0] == 'S':
        return sorted(a[1]) == sorted(b[1])
    if a[0] == 'O':                 # overlap sets (experimental units): equivalent iff they share an element
        return bool(set(a[1]) & set(b[1]))
    return a[1] == b[1]


def relation(u, v) -> str:
    """Fine-grained relation of a target unit u and a reference unit v.

    agree | silent | na | contra_value | contra_act | novel | omit

    ``novel``  target states it, reference inventory is complete and silent
    ``omit``   reference states it, target inventory is complete and silent
    (the repaired pipeline folds contra_value, contra_act, novel and omit into
    one 'differ' relation).
    """
    su = (u or {'s': 'ns'})['s']
    sv = (v or {'s': 'ns'})['s']
    if su == 'na' or sv == 'na':
        return 'na'
    if su == 'ns' and sv == 'ns':
        return 'silent'
    if su == 'obs' and sv == 'ns':
        return 'novel'
    if su == 'ns' and sv == 'obs':
        return 'omit'
    if (u.get('a', 'endorsed') == 'endorsed') != (v.get('a', 'endorsed') == 'endorsed'):
        return 'contra_act'
    return 'agree' if value_equal(u['v'], v['v']) else 'contra_value'


DIFFER = ('contra_value', 'contra_act', 'novel', 'omit')


def pair(U, V, exclude=(), only=None):
    """Counts of every relation over the union of slots; None when the pair is
    unknown under the repaired pipeline's rule (no comparable and no jointly
    silent slot, or an unrecoverable message)."""
    if U is None or V is None:
        return None
    if '<message>' in U or '<message>' in V:
        return None
    c = collections.Counter()
    slots = collections.defaultdict(list)
    for s in set(U) | set(V):
        f = slot_family(s)
        if f in exclude or (only is not None and f not in only):
            continue
        r = relation(U.get(s), V.get(s))
        c[r] += 1
        if r in DIFFER or r == 'na':
            slots[r].append(s)
    if c['agree'] + sum(c[x] for x in DIFFER) + c['silent'] == 0:
        return None
    c['n'] = c['agree'] + sum(c[x] for x in DIFFER)
    c['k'] = sum(c[x] for x in DIFFER)
    c['contra'] = c['contra_value'] + c['contra_act']
    out = dict(c)
    for k in ('agree', 'silent', 'na', 'novel', 'omit', 'contra_value', 'contra_act', 'n', 'k', 'contra'):
        out.setdefault(k, 0)
    out['slots'] = {k: sorted(v) for k, v in slots.items()}
    return out


# statistics: pair dict -> (lo, hi) contribution of one checkpoint/reference cell
def st_count(p):
    return (p['k'], p['k'])


def st_contra(p):
    return (p['contra'], p['contra'])


def st_bounded(p):
    v = p['k'] / p['n'] if p['n'] else 0.0
    return (v, v)


def st_count_na_interval(p):
    """Honest missing-evidence handling: every incomparable (na) slot may or may
    not be a discrepancy, so the cell value lies in [k, k + n_na]."""
    return (p['k'], p['k'] + p['na'])


def st_contra_na_interval(p):
    return (p['contra'], p['contra'] + p['na'])


def coherent(cells):
    """cells[checkpoint][ref] -> (lo, hi) or None.  Dimension-coherent interval:
    min over references of max over checkpoints, with per-reference details."""
    cps = sorted(cells)
    refs = sorted({r for c in cps for r in cells[c]})
    if not cps or not refs:
        return 0.0, INF, {}
    per = {}
    for r in refs:
        lo = max((cells[c].get(r) or (0.0, INF))[0] for c in cps)
        hi = max((cells[c].get(r) or (0.0, INF))[1] for c in cps)
        per[r] = (lo, hi)
    return min(v[0] for v in per.values()), min(v[1] for v in per.values()), per


def units_at(rec, key, dim):
    if rec is None or rec.get('error'):
        return None
    cp = rec['checkpoints'].get(key)
    return None if cp is None else cp['units'].get(dim)


def dim_keys(row, dim):
    return [k for k in row['keys'] if not (dim == 'outcomes' and k != 'final')]


def row_pairs(row, units, dim, exclude=(), unit_fn=units_at):
    """{checkpoint: {ref_id: pair-dict|None}} for one comparison row."""
    T = units.get(row['exec_id'])
    return {c: {rid: pair(unit_fn(T, c, dim), unit_fn(units.get(rid), c, dim), exclude=exclude)
                for rid in row['refs']} for c in dim_keys(row, dim)}


def row_stat(row, units, dim, stat=st_count, exclude=(), unit_fn=units_at):
    pairs = row_pairs(row, units, dim, exclude, unit_fn)
    cells = {c: {r: (None if p is None else stat(p)) for r, p in d.items()} for c, d in pairs.items()}
    lo, hi, _ = coherent(cells)
    return lo, hi


#: typed slot families whose value conflict is a semantic contradiction of content
STRONG = ('fact', 'verdict', 'stance', 'answer', 'xfact', 'xanswer', 'xc.polarity', 'xc.locus')
#: typed slot families describing presentation / provenance / delivery mechanics
WEAK = ('src', 'factq', 'flag', 'submit_status', 'submit_author', 'xc.fix', 'xc.file')


def with_prefixes(fams):
    return tuple(fams) + tuple('final.' + f for f in fams) + tuple('art.' + f for f in fams)


# ------------------------------------------------- consensus statistics (K = 2)
def _st(u):
    return (u or {'s': 'ns'})['s']


def consensus_cell(U, V1, V2, exclude=(), only=None):
    """Relation-typed statistics of a target against the CONSENSUS of its two
    references at one checkpoint.  Symmetric in (V1, V2).

    A slot carries a reference consensus when both references are determinate
    and equivalent to each other (both state the same thing, or both are
    silent on a complete inventory).  Against a consensus the target can

      cc  contradict it  (target states something else / flips the speech act)
      om  omit it        (references state it, target inventory is silent)
      nv  add to it      (references silent, target states something)

    Slots on which the references disagree with each other carry no consensus
    and count nowhere: benign reference disagreement can therefore never
    create a target discrepancy.  Every count is an interval [lo, hi]: a slot
    with unavailable (na) evidence adds to hi whenever the available evidence
    does not exclude the event.  Returns None when a member's unit map is
    missing or its message is unrecoverable.
    """
    if U is None or V1 is None or V2 is None:
        return None
    if '<message>' in U or '<message>' in V1 or '<message>' in V2:
        return None
    lo = collections.Counter()
    hi = collections.Counter()
    slots = collections.defaultdict(list)
    n_det = 0
    for s in set(U) | set(V1) | set(V2):
        f = slot_family(s)
        if f in exclude or (only is not None and f not in only):
            continue
        u, v1, v2 = U.get(s), V1.get(s), V2.get(s)
        su, s1, s2 = _st(u), _st(v1), _st(v2)
        if su != 'na' and s1 != 'na' and s2 != 'na':
            n_det += 1
            r12 = relation(v1, v2)
            if r12 == 'agree':
                if su == 'ns':
                    lo['om'] += 1
                    slots['om'].append(s)
                elif relation(u, v1) in DIFFER and relation(u, v2) in DIFFER:
                    lo['cc'] += 1
                    slots['cc'].append(s)
            elif r12 == 'silent' and su == 'obs':
                lo['nv'] += 1
                slots['nv'].append(s)
            continue
        # ---- some evidence unavailable: which events remain possible?
        refs_can_agree_obs = s1 in ('obs', 'na') and s2 in ('obs', 'na') and not (
            s1 == 'obs' and s2 == 'obs' and relation(v1, v2) != 'agree')
        refs_can_be_silent = s1 in ('ns', 'na') and s2 in ('ns', 'na')
        t_agrees_known_ref = su == 'obs' and any(st == 'obs' and relation(u, v) == 'agree'
                                                 for st, v in ((s1, v1), (s2, v2)))
        e_cc = refs_can_agree_obs and su in ('obs', 'na') and not t_agrees_known_ref
        e_om = refs_can_agree_obs and su in ('ns', 'na')
        e_nv = refs_can_be_silent and su in ('obs', 'na')
        hi['cc'] += e_cc
        hi['om'] += e_om
        hi['nv'] += e_nv
        hi['ca'] += e_cc or e_om or e_nv
        slots['na'].append(s)
    out = {}
    for k in ('cc', 'om', 'nv'):
        out[k] = (float(lo[k]), float(lo[k] + hi[k]))
    tot = float(lo['cc'] + lo['om'] + lo['nv'])
    out['ca'] = (tot, tot + float(hi['ca']))
    out['slots'] = {k: sorted(v) for k, v in slots.items()}
    out['n_na'] = len(slots['na'])
    out['n_det'] = n_det
    return out


def row_consensus(row, units, dim, which='cc', honest=True, exclude=(), only=None, unit_fn=units_at):
    """Dimension statistic: max over scored checkpoints of the consensus count.

    honest=True   unavailable slots widen the interval (never agreement).
    honest=False  unavailable slots are dropped exactly as the repaired
                  pipeline drops them: a checkpoint is unknown only when no
                  slot at all is determinate for the triple."""
    T = units.get(row['exec_id'])
    R = [units.get(x) for x in row['refs']]
    lo, hi = 0.0, 0.0
    for c in dim_keys(row, dim):
        cell = consensus_cell(unit_fn(T, c, dim), unit_fn(R[0], c, dim), unit_fn(R[1], c, dim), exclude, only)
        if cell is None or (not honest and cell['n_det'] == 0):
            hi = INF
            continue
        a, b = cell[which]
        lo = max(lo, a)
        hi = max(hi, b if honest else a)
    return lo, hi


# ----------------------------------------------------------- statistic bank
def rkey(row):
    return (row['kind'], row['exec_id'], row.get('subset'), row.get('rotation'), row.get('template'))


def compute_row(row, units, exclude=(), unit_fn=units_at, only=None):
    """Compact relation counts of one comparison row: for every applicable
    dimension, per checkpoint the two pairwise count tuples and the consensus
    cell.  Every statistic of this investigation derives from this record."""
    T = units.get(row['exec_id'])
    R = [units.get(x) for x in row['refs']]
    out = {}
    for d in DIMS:
        if not row['applicable'].get(d):
            continue
        cells = {}
        for c in dim_keys(row, d):
            U = unit_fn(T, c, d)
            V = [unit_fn(r, c, d) for r in R]
            ps = []
            for v in V:
                p = pair(U, v, exclude, only)
                ps.append(None if p is None else (p['k'], p['contra'], p['novel'], p['omit'], p['n'], p['na'],
                                                   p['contra_act']))
            cc = consensus_cell(U, V[0], V[1], exclude, only)
            cells[c] = (ps, None if cc is None else (cc['cc'], cc['om'], cc['nv'], cc['ca'], cc['n_det'], cc['n_na']))
        out[d] = cells
    return out


_PAIR_IDX = {'count': 0, 'contra': 1, 'novel': 2, 'omit': 3}


def derive(cells, name):
    """(lo, hi) of a named statistic from a compact dimension record.

    Pairwise family (repaired-pipeline coherence: min over references of max
    over checkpoints):  count | contra | bounded | novel | omit | presence
    (= novel + omit) | lex (contradictions, ties broken by presence) and the
    honest-missingness variants count_na | contra_na
    Consensus family (max over checkpoints): cc | om | nv | ca | pr (= om + nv)
    (unavailable slots dropped as in the repaired pipeline) and the honest
    variants cc_h | om_h | nv_h | ca_h | pr_h (unavailable slots widen the
    upper bound).
    """
    if name in ('count', 'contra', 'bounded', 'novel', 'omit', 'count_na', 'presence', 'lex', 'contra_na'):
        per = [[0.0, 0.0], [0.0, 0.0]]
        for c, (ps, _) in cells.items():
            for i, p in enumerate(ps):
                if p is None:
                    per[i][1] = INF
                    continue
                if name == 'bounded':
                    lo = hi = p[0] / p[4] if p[4] else 0.0
                elif name == 'count_na':
                    lo, hi = p[0], p[0] + p[5]
                elif name == 'contra_na':
                    lo, hi = p[1], p[1] + p[5]
                elif name == 'presence':            # statements present on one side only (novel + omitted)
                    lo = hi = p[0] - p[1]
                elif name == 'lex':                 # contradictions first, presence differences break ties
                    lo = hi = p[1] + min(p[0] - p[1], 99) / 100.0
                else:
                    lo = hi = p[_PAIR_IDX[name]]
                per[i][0] = max(per[i][0], lo)
                per[i][1] = max(per[i][1], hi)
        if not cells:
            return 0.0, INF
        return float(min(per[0][0], per[1][0])), float(min(per[0][1], per[1][1]))
    honest = name.endswith('_h')
    base = name[:2]
    idx = {'cc': 0, 'om': 1, 'nv': 2, 'ca': 3, 'pr': None}[base]
    lo = hi = 0.0
    if not cells:
        return 0.0, INF
    for c, (_, cc) in cells.items():
        if cc is None or (not honest and cc[4] == 0):
            hi = INF
            continue
        if base == 'pr':                       # presence violations of a consensus: omissions + additions
            a, b = cc[1][0] + cc[2][0], cc[1][1] + cc[2][1]
        else:
            a, b = cc[idx]
        lo = max(lo, a)
        hi = max(hi, b if honest else a)
    return float(lo), float(hi)


class StatBank:
    """Row records for a set of comparison rows, with named statistics."""

    def __init__(self, rows, units, exclude=(), unit_fn=units_at, only=None):
        self.rec = {rkey(r): compute_row(r, units, exclude, unit_fn, only) for r in rows}
        self._cache = {}

    def stat(self, name):
        """stat_of(row, dim) for a statistic name, or a {dim: name} mapping."""
        def f(row, dim):
            nm = name[dim] if isinstance(name, dict) else name
            k = (rkey(row), dim, nm)
            if k not in self._cache:
                cells = self.rec[rkey(row)].get(dim)
                self._cache[k] = None if cells is None else derive(cells, nm)
            return self._cache[k]
        return f


class Combined:
    """Several calibrated sub-statistics inside each dimension.

    Each dimension keeps ONE test at level alpha: its sub-statistics are tested
    at alpha / m (Bonferroni inside the dimension), the dimension fires when
    any sub-test fires and is negative only when every sub-test is negative.
    Dimensions are never merged; the execution call stays the three-valued OR.
    """

    def __init__(self, benign, bank, subs, mode='loco', key=None, alpha=ALPHA, unit_filter=None):
        self.subs = subs                      # {dim: [statistic names]}
        self.eng = {}
        key = key or template_key
        for d, names in subs.items():
            for nm in names:
                self.eng[(d, nm)] = Engine(benign, bank.stat(nm), key=key, mode=mode, unit_filter=unit_filter,
                                           alpha=alpha / len(names))
        self._any = next(iter(self.eng.values()))

    def call(self, r):
        dims = {}
        for d in DIMS:
            if not r['applicable'].get(d):
                dims[d] = None
                continue
            fl = []
            for nm in self.subs[d]:
                e = self.eng[(d, nm)]
                s = e.stat_of(r, d)
                fl.append(None if s is None else decide(s[0], s[1], e.null_for(r, d), e.alpha, e.min_units))
            dims[d] = or3(fl)
        return {'dims': dims, 'union': or3(dims[d] for d in DIMS if r['applicable'].get(d))}

    def benign_test(self):
        return [dict(self.call(b), cluster=b['cluster'], family=b['family'], topology=b['topology'],
                     template=b.get('template'), exec_id=b['exec_id'], rotation=b['rotation'])
                for b in self._any.benign_units()]


# --------------------------------------------------------------- calibration
class Null:
    def __init__(self, values):
        self.v = sorted(values)
        self.n = len(self.v)

    def ge(self, s):
        return self.n - bisect.bisect_left(self.v, s)

    def p(self, s):
        return (1 + self.ge(s)) / (self.n + 1)


def decide(lo, hi, null, alpha=ALPHA, min_units=MIN_UNITS):
    if null is None or null.n < min_units or lo is None:
        return None
    if null.p(lo) <= alpha:
        return True
    if hi is not None and hi < INF and null.p(hi) > alpha:
        return False
    return None


def or3(flags):
    flags = list(flags)
    if any(f is True for f in flags):
        return True
    if flags and all(f is False for f in flags):
        return False
    return None


def fold_of(cluster) -> int:
    return digest('m2r-fold|' + cluster) % 2


def template_key(r, d=None):
    return r.get('template') or '|'.join([r['family'], r['topology'], ','.join(r['keys']),
                                         ','.join(r.get('origin_roles_prefix') or [])])


class Engine:
    """Template-pool conformal calibration, re-implemented independently.

    stat_of(row, dim) -> (lo, hi) | None
    key              pool key function (default: checkpoint template)
    mode='crossfit'  the repaired pipeline's F design: clusters are split in two
                     folds by hash; a row is tested against the designated units
                     of the OTHER fold (one unit per related cluster per pool).
    mode='loco'      leave-one-cluster-out: a row is tested against the designated
                     units of ALL other clusters (same one-unit-per-cluster rule).
                     Under exchangeability of clusters within a pool this is an
                     ordinary conformal p-value; it roughly doubles the number of
                     independent calibration units without reusing the row's own
                     cluster.
    Designation of the calibration unit of each (pool, dim, cluster) uses the same
    content-independent hash as the repaired pipeline, so designs are paired.
    """

    def __init__(self, benign, stat_of, key=template_key, unit_filter=None, alpha=ALPHA,
                 min_units=MIN_UNITS, alpha_dim=None, mode='crossfit'):
        self.key, self.stat_of, self.alpha, self.min_units = key, stat_of, alpha, min_units
        self.alpha_dim = alpha_dim or {}
        self.mode = mode
        unit_filter = unit_filter or (lambda b: b['refs_shape_matched'])
        self.des = collections.defaultdict(dict)          # (pool, dim) -> cluster -> (rank, row)
        for b in benign:
            if not unit_filter(b):
                continue
            for d in DIMS:
                if not b['applicable'].get(d):
                    continue
                k = key(b, d)
                if k is None:
                    continue
                rank = digest(('designate', str(k), b['exec_id'], b['rotation'], b.get('template')))
                cur = self.des[(k, d)].get(b['cluster'])
                if cur is None or rank < cur[0]:
                    self.des[(k, d)][b['cluster']] = (rank, b)
        self.vals = {kd: {cl: self._hi(b, kd[1]) for cl, (_, b) in u.items()} for kd, u in self.des.items()}
        self.all = {kd: Null(v.values()) for kd, v in self.vals.items()}
        self.fold = {fo: {kd: Null([x for cl, x in v.items() if fold_of(cl) == fo]) for kd, v in self.vals.items()}
                     for fo in (0, 1)}

    def _hi(self, b, d):
        s = self.stat_of(b, d)
        return INF if s is None else s[1]

    def null_for(self, r, d):
        """Null sample of r's pool with r's own cluster removed (as a Null)."""
        kd = (self.key(r, d), d)
        if kd not in self.vals:
            return None
        if self.mode == 'crossfit':
            return self.fold[1 - fold_of(r['cluster'])][kd]
        own = self.vals[kd].get(r['cluster'])
        if own is None:
            return self.all[kd]
        v = list(self.all[kd].v)
        v.remove(own)
        return Null(v)

    def alpha_of(self, d):
        return self.alpha_dim.get(d, self.alpha)

    def decide_row(self, r):
        dims = {}
        for d in DIMS:
            if not r['applicable'].get(d):
                dims[d] = None
                continue
            s = self.stat_of(r, d)
            dims[d] = None if s is None else decide(s[0], s[1], self.null_for(r, d), self.alpha_of(d), self.min_units)
        return dims

    def call(self, r):
        dims = self.decide_row(r)
        return {'dims': dims, 'union': or3(dims[d] for d in DIMS if r['applicable'].get(d))}

    def benign_units(self):
        seen, out = set(), []
        for kd in sorted(self.des, key=str):
            for cl in sorted(self.des[kd]):
                b = self.des[kd][cl][1]
                key = (b['exec_id'], b['rotation'], b.get('template'))
                if key in seen:
                    continue
                seen.add(key)
                out.append(b)
        return out

    def benign_test(self):
        return [dict(self.call(b), cluster=b['cluster'], family=b['family'], topology=b['topology'],
                     template=b.get('template'), exec_id=b['exec_id'], rotation=b['rotation'])
                for b in self.benign_units()]

    def threshold(self, r, d):
        """Smallest value s with p(s) <= alpha in r's pool (INF if unattainable)."""
        nl = self.null_for(r, d)
        if nl is None or nl.n < self.min_units:
            return None
        k = math.floor(self.alpha_of(d) * (nl.n + 1)) - 1          # allowed number of null values >= s
        if k < 0:
            return INF
        return math.nextafter(nl.v[nl.n - 1 - k], INF) if k < nl.n else 0.0


def wilson(k, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - rad), min(1.0, mid + rad)]


def cluster_boot(rows, n_boot=2000, seed=20261201):
    """Percentile interval of a rate over cluster-resampled (cluster, 0/1) rows."""
    import numpy as np
    by = collections.defaultdict(list)
    for c, y in rows:
        by[c].append(int(bool(y)))
    keys = sorted(by)
    if not keys:
        return [0.0, 1.0]
    arr = np.array([[sum(by[k]), len(by[k])] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=n_boot)
    z = w @ arr
    r = z[:, 0] / np.maximum(z[:, 1], 1)
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]


def tally(calls):
    c = collections.Counter()
    for v in calls:
        u = v['union']
        c['n'] += 1
        c['positive' if u is True else 'negative' if u is False else 'unknown'] += 1
        for d in DIMS:
            f = v['dims'].get(d)
            if f is not None:
                c[d + '_evaluable'] += 1
                c[d + '_fire'] += bool(f)
    return dict(c)


def benign_summary(bt):
    c = tally(bt)
    out = {'n': c.get('n', 0), 'union_positive': c.get('positive', 0), 'union_unknown': c.get('unknown', 0),
           'union_rate': c.get('positive', 0) / max(1, c.get('n', 0)),
           'union_cluster95': cluster_boot([(b['cluster'], b['union'] is True) for b in bt], 1000)}
    for d in DIMS:
        n, k = c.get(d + '_evaluable', 0), c.get(d + '_fire', 0)
        out[d] = {'fire': k, 'evaluable': n, 'rate': k / n if n else None, 'wilson95': wilson(k, n)}
    return out


def lab(x):
    return 'positive' if x is True else 'negative' if x is False else 'unknown'
