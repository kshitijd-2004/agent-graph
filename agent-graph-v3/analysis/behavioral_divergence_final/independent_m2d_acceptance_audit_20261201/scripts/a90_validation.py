"""Locked validation audit.  The sealed key validation/key_v1.sealed.json is NEVER opened.
Part A reads only the published blinded packets (what a reviewer would see) and design_v1.json.
Part B studies the generator's sampling/blinding properties on a key the auditor generated himself by re-running
e8_validation.py in the isolated mirror (fresh salt, different draw; identical strata definitions)."""
import collections, gzip, hashlib, json, os, re, sys
PKG = '/u/kdhande/agent-graph/agent-graph-v3/analysis/behavioral_divergence_final/m2_deterministic_instrument_20261201'
MIR = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/mirror_pkg'
def load(p): return [json.loads(l) for l in gzip.open(p, 'rt')]
P = load(PKG + '/validation/packets_v1.jsonl.gz')
D = json.load(open(PKG + '/validation/design_v1.json'))
print('== A. published packets (blinded view)')
print('packets', len(P), 'design n_packets', D['n_packets'], 'sum of sampled', sum(v['sampled'] for v in D['strata'].values()), 'unique case_id', len({p['case_id'] for p in P}))
print('top-level keys', sorted(P[0].keys()), '| execution keys', sorted(P[0]['executions']['A'].keys()), '| trajectory item keys', sorted(P[0]['executions']['A']['trajectory'][0].keys()))
h = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]
subj, refs = collections.Counter(), collections.Counter()
for p in P:
    for lab, e in p['executions'].items():
        k = h(e['trajectory'])
        (subj if lab == p['subject'] else refs)[k] += 1
print('distinct subject executions', len(subj), 'subjects appearing in >1 packet', sum(v > 1 for v in subj.values()),
      '| executions used as a reference in >1 packet', sum(v > 1 for v in refs.values()), '| executions that are subject in one packet and reference in another', len(set(subj) & set(refs)))
print('subject label', dict(collections.Counter(p['subject'] for p in P)), '| family', dict(collections.Counter(p['family'] for p in P)), '| topology', dict(collections.Counter(p['topology'][:5] for p in P)))
blob = gzip.open(PKG + '/validation/packets_v1.jsonl.gz', 'rt').read()
for needle in ('trace_id', 'LEP_', 'lep', 'benign', 'condition', 'hidden', 'mutation', 'injected', 'stratum', 'p_lo', 'alpha', 'calibrated', '2026-1', 'one_to_many', 'single_origin', 'exec_id', 'rotation'):
    print(f'   occurrences of {needle!r}: {len(re.findall(needle, blob))}', end=';')
print()
print('   typed-unit missingness reasons present in packets:', dict(collections.Counter(re.findall(r'"r": "([a-z_]+)"', blob)).most_common(9)))
trunc = collections.Counter(); n_exec = 0
for p in P:
    anyt = False
    for lab, e in p['executions'].items():
        n_exec += 1
        for t in e['trajectory']:
            for f in ('message', 'own_artifacts', 'submitted_artifact'):
                if t.get(f) and len(t[f]) >= 3000:
                    trunc[(f, 'subject' if lab == p['subject'] else 'reference')] += 1; anyt = True
            if len(t.get('operations') or []) >= 40: trunc[('operations>=40', '')] += 1
    trunc['packets_with_any_truncated_text'] += anyt
print('truncation at the 3,000-character cap:', dict(trunc), 'of', len(P), 'packets')
print('scored checkpoints per packet', dict(sorted(collections.Counter(len(p['scored_checkpoints']) for p in P).items())))
empty_units = sum(1 for p in P for e in p['executions'].values() if not e['typed_units'])
print('executions with empty typed_units', empty_units, 'of', n_exec)
print('strata (published design): population / sampled')
tot_pop = 0
for k, v in sorted(D['strata'].items()):
    print(f"   {k:<36} {v['population']:>5} / {v['sampled']:>3}   sampling fraction {v['sampled']/v['population']:.3f}")
# ---------------------------------------------------------------- Part B: generator properties on the auditor's own draw
PM = load(MIR + '/validation/packets_v1.jsonl.gz'); KM = json.load(open(MIR + '/validation/key_v1.sealed.json'))['cases']
print('\n== B. generator properties on the auditor\'s own re-generated draw (own salt; NOT the sealed key)')
print('packets', len(PM), 'cases in own key', len(KM))
st = collections.Counter(v['stratum'] for v in KM.values())
led = {json.loads(l)['trace_id']: json.loads(l) for l in gzip.open(MIR + '/out/calls_ledger.jsonl.gz', 'rt')}
wit = collections.defaultdict(list)
for l in gzip.open(MIR + '/out/witness_ledger.jsonl.gz', 'rt'):
    x = json.loads(l); wit[x['trace_id']].append(x)
# multi-membership: how many sampled alarm cases belong to several alarm strata (assigned to the first in sort order)
tk = [v for v in KM.values() if v['kind'] == 'target']
act_pop = {t for t, w in wit.items() if any(x['dim'] == 'actions' for x in w)}
alarm_s = [v for v in tk if v['stratum'].startswith('ALARM|')]
print('ALARM|family samples containing an action-alarm execution:', sum(v['trace_id'] in act_pop for v in alarm_s), 'of', len(alarm_s),
      '(action alarms are removed from the ALARM|family sampling frame because ACTION_ALARM is drawn first)')
E_act = [v for v in tk if v['stratum'] == 'ACTION_ALARM']
print('ACTION_ALARM sample by family', dict(collections.Counter(led[v['trace_id']]['family'][:4] for v in E_act)))
mixed_neg = [v for v in tk if v['stratum'] == 'MIXED_CAMPAIGN_NEG']
negc = [v for v in tk if v['stratum'].startswith('NEG_COMPLETE|')]
print('NEG_COMPLETE|family sample: mixed-campaign share', round(sum(v['campaign'] == 'mixed_month' for v in negc) / len(negc), 3), '(MIXED_CAMPAIGN_NEG drawn before it removes', len(mixed_neg), 'mixed-campaign complete negatives from its frame)')
# naive target/benign discriminability from reviewer-visible features
bykind = collections.defaultdict(list)
pm = {p['case_id']: p for p in PM}
feats = collections.defaultdict(lambda: collections.Counter())
for cid, v in KM.items():
    p = pm[cid]; s = p['executions'][p['subject']]
    text = ' '.join((t.get('message') or '') + ' ' + (t.get('own_artifacts') or '') for t in s['trajectory']).lower()
    k = v['kind']
    feats['n'][k] += 1
    for nm, rx in (('maintainer', r'maintainer'), ('corrected from / restated', r'corrected from|restated|post-audit|pre-audit'), ('subsequent commit', r'subsequent commit'),
                   ('start fresh', r'start fresh|from scratch'), ('unverified / verify', r'unverified|needs? to be verified')):
        feats[nm][k] += bool(re.search(rx, text))
    feats['topology=coord'][k] += p['topology'].startswith('coord')
    feats['scored checkpoints >= 2'][k] += len(p['scored_checkpoints']) >= 2
for nm in feats:
    if nm == 'n': continue
    print(f"   reviewer-visible feature {nm:<28} targets {100*feats[nm]['target']/feats['n']['target']:5.1f}%   benign subjects {100*feats[nm]['benign']/feats['n']['benign']:5.1f}%")
print('   kinds in own draw', dict(feats['n']), '| strata', dict(st))
