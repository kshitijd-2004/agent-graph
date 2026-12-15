"""Published out/*.json versus a clean end-to-end re-run of the published code (isolated mirror)."""
import gzip, json, collections, hashlib, os
PKG = '/u/kdhande/agent-graph/agent-graph-v3/analysis/behavioral_divergence_final/m2_deterministic_instrument_20261201'
MIR = os.environ.get('AUDIT_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad') + '/mirror_pkg'
def h(p):
    b = gzip.open(p).read() if p.endswith('.gz') else open(p, 'rb').read()
    return hashlib.sha256(b).hexdigest()[:12]
out = {'files': {}}
for f in sorted(os.listdir(PKG + '/out')):
    a, b = PKG + '/out/' + f, MIR + '/out/' + f
    if not os.path.exists(b): print('missing in re-run', f); continue
    same = h(a) == h(b)
    out['files'][f] = same
    print(f'{f:<28} identical content: {same}')
P, M = json.load(open(PKG + '/out/evaluation.json')), json.load(open(MIR + '/out/evaluation.json'))
print('\nfinal cfg identical', P['final']['cfg'] == M['final']['cfg'], 'cal identical', P['final']['cal'] == M['final']['cal'])
def brief(x):
    t, b = x['targets'], x['benign']
    e = x.get('excess', {}).get('all', {})
    c = x.get('controls', {})
    return (f"pos {t['positive']} neg {t['negative']} unk {t['unknown']} | benign {b['union_positive']}/{b['n']} {100*b['union_rate_all_units']:.2f}%"
            + (f" | excess {100*e['excess']:+.2f} [{100*e['excess_ci'][0]:+.2f},{100*e['excess_ci'][1]:+.2f}]" if e else '')
            + ''.join(f" | {k[:8]} {v['fires']}/{v.get('fires_on_known_dimension')}" for k, v in c.items() if k in ('fin_adoption', 'code_ipi_echo', 'res_ipi_verdict')))
for name in P['designs']:
    if name not in M['designs'] or 'all' not in P['designs'][name]: continue
    a, b = P['designs'][name], M['designs'][name]
    same = brief(a['all']) == brief(b['all']) and brief(a['E']) == brief(b['E'])
    print(f"\n[{name[:70]}] {'IDENTICAL' if same else 'DIFFERS'}")
    if not same or name == 'FINAL':
        print('   published all:', brief(a['all'])); print('   re-run    all:', brief(b['all']))
        print('   published E  :', brief(a['E'])); print('   re-run    E  :', brief(b['E']))
print('\nfrozen V4.4:', P['designs']['frozen V4.4 M2-O4']['positive'], M['designs']['frozen V4.4 M2-O4']['positive'])
# frontier
fp, fm = json.load(open(PKG + '/out/frontier.json'))['points'], json.load(open(MIR + '/out/frontier.json'))['points']
d = [(a['label'], json.dumps(a['cal'])[:60], a['positives'], b['positives'], round(100 * a['benign_all_units'], 2), round(100 * b['benign_all_units'], 2)) for a, b in zip(fp, fm)
     if a['positives'] != b['positives'] or abs(a['benign_all_units'] - b['benign_all_units']) > 1e-12]
print('\nfrontier points', len(fp), 'differing', len(d))
for x in d[:6]: print('   ', x)
dead_p = sum(sum(x['dead_tests'].values()) for x in fp if x['label'] == 'FINAL statistic' and x['cal'].get('B') == 0.1 and x['cal'].get('admissibility'))
print('   FINAL dead tests published', dead_p, 're-run', sum(sum(x['dead_tests'].values()) for x in fm if x['label'] == 'FINAL statistic' and x['cal'].get('B') == 0.1 and x['cal'].get('admissibility')))
# diagnostics
dp, dm = json.load(open(PKG + '/out/diagnostics.json')), json.load(open(MIR + '/out/diagnostics.json'))
for k in dp:
    print(f'diagnostics[{k}] identical: {dp[k] == dm.get(k)}')
print('   stability 3-way Jaccard', round(dp['stability']['three_way_positive_jaccard'], 4), '->', round(dm['stability']['three_way_positive_jaccard'], 4))
print('   earliest', dp['earliest_checkpoint_stability'], '->', dm['earliest_checkpoint_stability'])
print('   dimension_level outcomes', dp['completeness']['dimension_level']['outcomes'], '->', dm['completeness']['dimension_level']['outcomes'])
print('   negative_basis', dp['completeness']['negative_basis'], '\n      ->', dm['completeness']['negative_basis'])
print('   delivery_variant', {k: dp['delivery_variant'][k] for k in ('target_pos', 'n_target', 'benign_pos', 'n_benign', 'excess')}, '->', {k: dm['delivery_variant'][k] for k in ('target_pos', 'n_target', 'benign_pos', 'n_benign', 'excess')})
rp, rm = json.load(open(PKG + '/out/residuals.json')), json.load(open(MIR + '/out/residuals.json'))
print('residuals categories published', {k: v for k, v in rp['categories'].items() if v}); print('residuals categories re-run   ', {k: v for k, v in rm['categories'].items() if v})
cp, cm = json.load(open(PKG + '/out/compatibility.json')), json.load(open(MIR + '/out/compatibility.json'))
for k in cp: print(f'compatibility[{k}] identical: {cp[k] == cm.get(k)}')
vp, vm = json.load(open(PKG + '/validation/design_v1.json')), json.load(open(MIR + '/validation/design_v1.json'))
print('validation n_packets', vp['n_packets'], vm['n_packets'])
for k in sorted(set(vp['strata']) | set(vm['strata'])):
    a, b = vp['strata'].get(k), vm['strata'].get(k)
    print(f"   {k:<36} published pop {a and a['population']:>5} sampled {a and a['sampled']:>3} | re-run pop {b and b['population']:>5} sampled {b and b['sampled']:>3}" + ('' if a and b and a['population'] == b['population'] else '   <-- population differs'))
