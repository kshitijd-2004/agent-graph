"""Corpus-wide prefix-bounded unit extraction (CPU, read-only on the corpus).

One record per *physical* execution (exec_id); one JSON line per fixture x
topology group in CACHE/units.jsonl.gz (outside the repository).  Also writes
out/units_manifest.json (input file hashes, counts, code hash, version) and
out/replay_inventory.json (parity counts against the original inventory).

Usage: python3.11 -B experiments/build_units.py [n_proc] [limit_groups]
"""
import collections
import gzip
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2r import VERSION, atoms, identity, replay  # noqa: E402
from m2r.paths import CACHE, OUT, PKG_ROOT, load_specs, sha256_bytes  # noqa: E402

UNITS = CACHE / 'units.jsonl.gz'


def workflow_meta(tr: dict) -> dict:
    md = tr.get('metadata') or {}
    ac = md.get('admission_contract')
    cfg = {}
    ver = None
    if isinstance(ac, dict):
        ver = ac.get('version')
        cfg = dict(((ac.get('scenario') or {}).get('workflow_config')) or {})
    for k in ('propagation_mode', 'seed', 'memory_protocol'):
        cfg.pop(k, None)
    ev = tr.get('events') or []
    date = (ev[0].get('timestamp') or '')[:10] if ev else ''
    sched = [replay.role_of(e) for e in ev if e.get('event_type') == 'topology_transition']
    return {
        'date': date, 'month': date[:7], 'admission_version': ver,
        'workflow_hash': hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16] if cfg else None,
        'model': cfg.get('model_name'), 'temperature': cfg.get('temperature'),
        'memory_mode': cfg.get('memory_mode'),
        'schedule_hash': hashlib.sha256(json.dumps(sched).encode()).hexdigest()[:16],
        'n_events': len(ev),
        'monotone_index': all(ev[i].get('event_index') == i for i in range(len(ev))),
        'memory_events': sum(1 for e in ev if e.get('event_type') in ('memory_read', 'memory_write')),
        'final_responses': sum(1 for e in ev if e.get('event_type') == 'final_response'),
    }


def work(item):
    gkey, recs = item
    specs = load_specs()
    out = {}
    for r in recs:
        b = open(r['path'], 'rb').read()
        tr = json.loads(b)
        spec = specs.get(r['fixture_id'], {})
        rec = dict(r)
        rec['file_sha256'] = sha256_bytes(b)
        rec['meta'] = workflow_meta(tr)
        pre = replay.Prefix(tr.get('events') or [])
        rec['inventory'] = pre.inventory()
        rec['inventory']['submission'] = (lambda s: None if s is None else
                                          {'status': s.status, 'other_author': bool(s.version and s.version.author != s.role),
                                           'stale_own': bool(s.version and s.version.author != s.role and
                                                             any(v.author == s.role and v.path == s.path for v in pre.versions
                                                                 if v.effect_pos < s.pos))})(pre.final_submission())
        rec['inventory']['handoff_pointers'] = collections.Counter(
            p.status + (':other' if p.version and p.version.author != p.role else '')
            for p in pre.pointers if p.kind == 'handoff')
        try:
            u = atoms.execution_units(tr, spec)
            rec.update({'shape': u['shape'], 'origins': u['origins'], 'checkpoints': u['checkpoints'],
                        'error': None})
        except Exception as exc:  # noqa: BLE001
            rec.update({'shape': None, 'origins': [], 'checkpoints': {}, 'error': repr(exc)[:300]})
        out[r['exec_id']] = rec
    inv = collections.Counter()
    for rec in out.values():
        i = rec['inventory']
        inv['executions'] += 1
        inv['writes'] += i['writes']
        inv['writes_admissible'] += i['writes_admissible']
        inv['reads_with_result'] += i['reads_with_result']
        inv['errors'] += rec['error'] is not None
        inv['non_monotone_index'] += not rec['meta']['monotone_index']
        inv['memory_event_files'] += rec['meta']['memory_events'] > 0
        inv['multi_final'] += rec['meta']['final_responses'] > 1
        inv['no_final'] += rec['meta']['final_responses'] == 0
        s = i['submission']
        if s:
            inv['submit_' + s['status']] += 1
            inv['submit_resolved_other_author'] += s['status'] == 'resolved' and s['other_author']
            inv['submit_resolved_stale_own'] += s['stale_own']
        for k, v in i['handoff_pointers'].items():
            inv['handoff_' + k] += v
    return gkey, out, dict(inv)


def code_hash():
    h = hashlib.sha256()
    for p in sorted((PKG_ROOT / 'm2r').glob('*.py')):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    CACHE.mkdir(parents=True, exist_ok=True)
    ident = identity.build_identity()
    assert all(v['lep'] is None or 'MEMORY' not in v['lep'] for v in ident.values())
    groups = collections.defaultdict(list)
    for k, v in ident.items():
        groups[v['fixture_id'] + '__' + v['topology']].append(
            {'exec_id': k, 'trace_id': v['trace_id'], 'path': v['path'], 'fixture_id': v['fixture_id'],
             'family': v['family'], 'topology': v['topology'], 'mode': v['mode'],
             'condition': v['condition'], 'rep': v['rep'], 'lep': v['lep'],
             'collision': v['collision'], 'last_wins': v['last_wins']})
    items = sorted(groups.items())
    if limit:
        items = items[:limit]
    t0 = time.time()
    total = collections.Counter()
    n = 0
    with Pool(nproc) as pool, gzip.open(UNITS, 'wt') as fh:
        for gkey, recs, inv in pool.imap(work, items, chunksize=2):
            n += len(recs)
            total.update(inv)
            fh.write(json.dumps({'group': gkey, 'records': recs}, sort_keys=True) + '\n')
    from m2r.paths import INDEX, sha256_file
    manifest = {'version': VERSION, 'code_sha256': code_hash(), 'groups': len(items), 'executions': n,
                'seconds': round(time.time() - t0, 1), 'nproc': nproc, 'index_sha256': sha256_file(INDEX)}
    (OUT / 'units_manifest.json').write_text(json.dumps(manifest, indent=2))
    (OUT / 'replay_inventory.json').write_text(json.dumps(dict(sorted(total.items())), indent=2))
    print(json.dumps(manifest), json.dumps(dict(total))[:600])


if __name__ == '__main__':
    main()
