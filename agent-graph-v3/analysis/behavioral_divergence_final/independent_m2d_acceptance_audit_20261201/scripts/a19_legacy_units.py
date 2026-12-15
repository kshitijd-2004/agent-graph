"""Root cause of the reproducibility gap, made constructive.

The published ledgers were computed from a unit cache written BEFORE the last edit of m2d/units.py.  The only
difference between that cache and the units the published code produces is the state of submitted-artifact
('art.') slots when the final submission pointer is empty or names an input document the run only read:

    cache behind the published numbers   {'s': 'na', 'r': 'unresolved_pointer_<status>'}   (unavailable)
    published code (m2d/units.py)        {'s': 'ns', 'r': 'delivered_<status>'}            (not stated)

This script rewrites the units of a clean re-run with the earlier rule.  If the result reproduces the published
ledger call for call (a21_ledger_check.py), the gap is fully explained by that one rule.

usage: a19_legacy_units.py <regenerated m2d_cache> <output cache dir>"""
import gzip, json, os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
n = 0
with gzip.open(f'{src}/units.jsonl.gz', 'rt') as fi, gzip.open(f'{dst}/units.jsonl.gz', 'wt') as fo:
    for line in fi:
        g = json.loads(line)
        for rec in g['records'].values():
            for cp in rec.get('checkpoints', {}).values():
                for s, u in (cp['units'].get('outcomes') or {}).items():
                    if s.startswith('art.') and u.get('s') == 'ns' and str(u.get('r', '')).startswith('delivered_'):
                        u['s'] = 'na'; u['r'] = 'unresolved_pointer_' + u['r'][len('delivered_'):]; n += 1
        fo.write(json.dumps(g, sort_keys=True) + '\n')
for f in ('frame.pkl', 'docs.jsonl.gz', 'admissibility.npz'):
    if os.path.exists(f'{src}/{f}'):
        shutil.copyfile(f'{src}/{f}', f'{dst}/{f}')
print('units rewritten with the earlier pointer rule:', n)
