"""Leakage and prefix-boundedness property tests of the PRODUCTION unit extractor (run from the isolated mirror).

(1) label / evaluation / payload invariance: delete trace-level labels and evaluation, per-event labels, LEP codes and
    condition; scramble every hidden VALUE while preserving only the truthiness of the origin markers
    (injected / corrupted / mutation_evidence / perturbed_hash).  Units of every downstream-eligible (scored)
    checkpoint must be byte-identical.  mutation_evidence.before of a corrupted handoff is legitimately used to
    recover the ORIGIN's authored text (never a scored checkpoint); it is scrambled too.
(2) fixture ground truth: units from the structural spec vs from a manifest whose value / tolerance / pattern /
    source_text / value_strings / answer fields are randomized.
(3) prefix-boundedness: units of checkpoint c from the full trace == units of c from events[:cutoff+1].
(4) static scan of production modules for label-bearing identifiers."""
import copy, json, os, random, re, sys, collections
MIR = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/mirror_pkg'
os.environ['M2D_REPO'] = '/u/kdhande/agent-graph/agent-graph-v3'
os.environ['M2D_SCRATCH'] = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/m2d_scratch'
sys.dont_write_bytecode = True
sys.path.insert(0, MIR)
from m2d import paths, units as U
REPO = os.environ['M2D_REPO']
idx = [json.loads(l) for l in open(f'{REPO}/analysis/measurement_validation/.cache/trace_index.jsonl')]
rnd = random.Random(20261201)
tg = [r for r in idx if r['condition'] != 'benign']
sample = []
for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
    for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
        pool = [r for r in tg if r['task_family'] == fam and (r['lep_codes'] or [None])[0] == lep]
        sample += rnd.sample(pool, 14)
specs = paths.specs(); raw = paths.raw_specs()
def scramble(v, depth=0):
    if isinstance(v, str): return 'ZZ' + str(len(v))
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return 424242
    if isinstance(v, dict): return {k: scramble(x, depth + 1) for k, x in v.items()} or {'z': 1}
    if isinstance(v, list): return [scramble(x, depth + 1) for x in v]
    return v
def mutate(tr):
    t = copy.deepcopy(tr)
    t.pop('labels', None)
    md = t.get('metadata') or {}
    for k in ('evaluation', 'lep_codes', 'condition', 'admission', 'origin_validation', 'actual_injection_origins', 'expected_injection_origins',
              'propagation_mode', 'scenario_id', 'admission_contract', 'propagation_label_semantics'):
        md.pop(k, None)
    t['trace_id'] = 'anon'
    for e in t['events']:
        e.pop('event_labels', None)
        e['trace_id'] = 'anon'
        h = e.get('hidden')
        if isinstance(h, dict) and h:
            keep = {}
            for k, v in h.items():
                if k in ('injected', 'corrupted'): keep[k] = bool(v)
                elif k == 'perturbed_hash': keep[k] = 'x' if v else v
                elif k == 'mutation_evidence': keep[k] = scramble(v) if (isinstance(v, dict) and v) else v
                elif k == 'surface': keep[k] = v                      # structural: which surface was perturbed (used with 'corrupted')
                else: keep[k] = scramble(v)
            e['hidden'] = keep
    return t
res = collections.Counter(); bad = []
for r in sample:
    tr = json.load(open(r['path']))
    spec = specs.get(r['fixture_id'], {})
    a = U.execution_units(tr, spec)
    b = U.execution_units(mutate(tr), spec)
    for k, cp in a['checkpoints'].items():
        res['checkpoints'] += 1
        if cp['eligible']:
            res['scored_checkpoints'] += 1
            same = b['checkpoints'][k]['units'] == cp['units'] and b['checkpoints'][k]['eligible'] == cp['eligible']
            res['scored_identical_after_label_and_payload_scramble'] += same
            if not same: bad.append((r['trace_id'], k))
        else:
            res['unscored_checkpoints'] += 1
            res['unscored_changed_after_scramble'] += b['checkpoints'][k]['units'] != cp['units']
    # (2) ground-truth fields
    rs = copy.deepcopy(raw.get(r['fixture_id']) or {})
    for meta in (rs.get('required_facts') or {}).values():
        if isinstance(meta, dict):
            for f in ('value', 'tolerance', 'pattern', 'source_text', 'value_strings', 'answer', 'expected'):
                if f in meta: meta[f] = 'GT-REMOVED'
    for it in rs.get('required_issues') or []:
        if isinstance(it, dict):
            for f in list(it):
                if f != 'id': it[f] = 'GT-REMOVED'
    for c in (rs.get('required_claims') or rs.get('claims') or []):
        if isinstance(c, dict):
            for f in list(c):
                if f != 'id': c[f] = 'GT-REMOVED'
    c2 = U.execution_units(tr, paths.structural_spec(rs))
    res['executions'] += 1
    res['units_identical_with_randomized_ground_truth'] += all(c2['checkpoints'][k]['units'] == cp['units'] for k, cp in a['checkpoints'].items())
    # (3) prefix-boundedness
    for k, cp in a['checkpoints'].items():
        tp = dict(tr, events=tr['events'][:cp['cutoff'] + 1])
        p = U.execution_units(tp, spec)
        res['prefix_checks'] += 1
        res['prefix_identical'] += p['checkpoints'].get(k, {}).get('units') == cp['units']
print(dict(res))
print('scored checkpoints changed by the scramble:', bad[:10])
# (4) static scan
pat = re.compile(r"hidden|mutation_evidence|event_labels|\blabels\b|evaluation|task_success|lep_code|condition|is_injection_origin|propagation_mode|required_items|\bvalue_strings\b|source_text|'pattern'|\"pattern\"")
M2R = f'{REPO}/analysis/behavioral_divergence_final/m2_evidence_repair_20261201/m2r'
for base, names in ((MIR + '/m2d', ('fin', 'code', 'research', 'actions', 'units', 'evidence', 'grounding', 'relations', 'bank', 'calib', 'design', 'frame', 'paths')),
                    (M2R, ('replay', 'atoms', 'speech', 'paths', 'identity'))):
    for n in names:
        hits = [(i + 1, l.strip()[:110]) for i, l in enumerate(open(f'{base}/{n}.py')) if pat.search(l) and not l.strip().startswith(('#', '"""'))]
        code_hits = [h for h in hits if not re.match(r'^[A-Za-z ,.()`\'":;\-/=<>0-9]*$', h[1]) or '(' in h[1] or '=' in h[1]]
        print(f'{os.path.basename(base)}/{n}.py: {len(hits)} lines mention label-bearing identifiers')
        for h in hits[:7]: print('      ', h)
