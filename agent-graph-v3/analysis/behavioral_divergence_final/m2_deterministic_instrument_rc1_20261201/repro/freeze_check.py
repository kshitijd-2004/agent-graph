"""Byte-identity gate of the freeze (and publication of the first run).

    freeze_check.py RUN1 RUN2 RESULT.json          compare two complete runs
    freeze_check.py --publish RUN1 RESULT.json OUT copy RUN1/out into OUT if RESULT says identical

Compared: every file of RUN/out (the scientific outputs: ledgers, diagnostics, report
tables, manifests) byte for byte, and every stage stamp (stage key and the SHA-256 of
every intermediate the stage wrote: units, frame, relation banks, controls, regenerated
prior pipelines, the clean re-run of the published code).  Logs and timings are not
scientific outputs and are not compared."""
import hashlib
import json
import shutil
import sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


SINGLE_RUN_OUTPUTS = {'comparison.json'}          # before/after table: needs the 0.9.0 reproduction (run1 only)
SINGLE_RUN_STAGES = {'ref090', 'compare'}


def _norm(name, path):
    """provenance / output manifests list the single-run stages and files; compare the rest."""
    if name == 'provenance.json':
        d = json.loads(Path(path).read_text())
        d['stage_keys'] = {k: v for k, v in d['stage_keys'].items() if k not in SINGLE_RUN_STAGES}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    if name == 'output_manifest.json':
        d = {k: v for k, v in json.loads(Path(path).read_text()).items() if k not in SINGLE_RUN_OUTPUTS | {'provenance.json'}}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return sha(path)


def compare(r1, r2, res_path):
    r1, r2 = Path(r1), Path(r2)
    o1 = {p.name: _norm(p.name, p) for p in sorted((r1 / 'out').iterdir()) if p.is_file()}
    o2 = {p.name: _norm(p.name, p) for p in sorted((r2 / 'out').iterdir()) if p.is_file()}
    files = {n: {'run1': o1.get(n), 'run2': o2.get(n), 'identical': o1.get(n) == o2.get(n) and n in o1}
             for n in sorted(set(o1) | set(o2)) if n not in SINGLE_RUN_OUTPUTS}
    stages = {}
    for st in sorted((r1 / 'stages').iterdir()):
        if st.name in SINGLE_RUN_STAGES:
            continue
        a = json.loads((st / 'STAMP.json').read_text())
        bp = r2 / 'stages' / st.name / 'STAMP.json'
        b = json.loads(bp.read_text()) if bp.exists() else {}
        diff = sorted(k for k in set(a['outputs']) | set(b.get('outputs', {}))
                      if a['outputs'].get(k) != b.get('outputs', {}).get(k))
        stages[st.name] = {'key_run1': a['key'], 'key_run2': b.get('key'), 'same_key': a['key'] == b.get('key'),
                           'intermediates': len(a['outputs']), 'differing_intermediates': diff}
    ok = all(v['identical'] for v in files.values()) and all(v['same_key'] and not v['differing_intermediates']
                                                             for v in stages.values())
    res = {'identical': ok, 'outputs': files, 'stages': stages,
           'single_run_only': {'outputs': sorted(SINGLE_RUN_OUTPUTS), 'stages': sorted(SINGLE_RUN_STAGES),
                               'reason': 'clean re-run of the published 0.9.0 code for the before/after table; not part of '
                                         'the instrument; reproduced once (run1), hash-pinned in run1 provenance'},
           'tests_run1': (r1 / 'tests.txt').read_text().strip().splitlines()[-1:],
           'tests_run2': (r2 / 'tests.txt').read_text().strip().splitlines()[-1:],
           'protected_run1': json.loads((r1 / 'protected_integrity.json').read_text()).get('identical'),
           'protected_run2': json.loads((r2 / 'protected_integrity.json').read_text()).get('identical')}
    Path(res_path).write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print('identical' if ok else 'DIFFERENT', sum(not v['identical'] for v in files.values()), 'output files differ;',
          sum(bool(v['differing_intermediates']) or not v['same_key'] for v in stages.values()), 'stages differ')
    return ok


def publish(r1, res_path, out):
    res = json.loads(Path(res_path).read_text())
    if not res['identical']:
        sys.exit('refusing to publish: the two runs are not byte-identical')
    out = Path(out)
    out.mkdir(exist_ok=True)
    for p in out.iterdir():
        if p.is_file():
            p.unlink()
    for p in sorted((Path(r1) / 'out').iterdir()):
        shutil.copy2(p, out / p.name)
    prov = json.loads((out / 'provenance.json').read_text())
    freeze = {'version': prov['version'], 'byte_identical_runs': True,
              'ledger_sha256': sha(out / 'calls_ledger.jsonl.gz'),
              'witness_ledger_sha256': sha(out / 'witness_ledger.jsonl.gz'),
              'implementation_digest': prov['implementation_digest'],
              'configuration_sha256': hashlib.sha256(json.dumps(prov['configuration'], sort_keys=True).encode()).hexdigest(),
              'inputs_manifest_sha256': prov['inputs_manifest_sha256'],
              'output_manifest_sha256': sha(out / 'output_manifest.json'),
              'tests': res['tests_run1'], 'protected_artifacts_unchanged': [res['protected_run1'], res['protected_run2']],
              'stages_compared': len(res['stages']), 'outputs_compared': len(res['outputs']),
              'single_run_only': res['single_run_only'],
              'run1_resumed': Path(r1).with_suffix('.resumed').exists() or Path(str(r1) + '.resumed').exists()}
    (out / 'FREEZE.json').write_text(json.dumps(freeze, indent=1, sort_keys=True) + '\n')
    shutil.copy2(res_path, out / 'freeze_check.json')
    print(json.dumps(freeze, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == '--publish':
        publish(*sys.argv[2:5])
    else:
        sys.exit(0 if compare(*sys.argv[1:4]) else 1)
