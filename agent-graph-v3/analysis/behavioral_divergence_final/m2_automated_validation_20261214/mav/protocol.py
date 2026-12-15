"""Protocol freeze: hash-commit prompts, decoding, gates, sample selection and analysis rules BEFORE any real execution
is adjudicated; then record the one-shot reader qualification.  No M2 import.

    python -B -m mav.protocol freeze --out PROTOCOL.json --decoding decoding/*.json \
        --sample controls_manifest.json key_known.json packets_A_raw_known.jsonl.gz packets_B_units_known.jsonl.gz \
                 design_v3.json packets_A_raw_v3.jsonl.gz packets_B_units_v3.jsonl.gz
    python -B -m mav.protocol qualify --protocol PROTOCOL.json --results known_answer_results.json \
        --readings gpt=<k1 dir> gemma=<k1 dir>
    python -B -m mav.protocol verify --protocol PROTOCOL.json

``require`` is called by the reader before it reads the locked v3 set and by the scorer before it unseals the key.
Sealed keys are never hashed or opened here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
CODE = ['mav/plan.py', 'mav/prompts.py', 'mav/reader.py', 'mav/blinding.py', 'mav/score.py', 'mav/stats.py',
        'mav/textops.py', 'mav/traceops.py', 'mav/controls.py', 'mav/protocol.py',
        'm2ctx/ctx.py', 'm2ctx/sources.py', 'm2ctx/score_controls.py', 'm2ctx/packets.py', 'm2ctx/mirror.py',
        'm2ctx/sensitivity.py', 'ANALYSIS_PLAN.md', 'mav/tokens.py', 'slurm/read.sbatch',
        'slurm/k4_mirror.sh']


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def code_hashes() -> dict:
    return {c: _sha(PKG / c) for c in CODE}


#: files open for development after the plan freeze (ANALYSIS_PLAN.md sec. 4: at most one prompt revision on k1_dev)
DEV_OPEN = ('mav/prompts.py',)
RULE_FILES = ('ANALYSIS_PLAN.md', 'mav/plan.py')


def plan_files() -> list:
    return [c for c in CODE if c not in DEV_OPEN] + sorted(str(p.relative_to(PKG)) for p in (PKG / 'decoding').glob('*.json'))


def plan_freeze(out, note):
    out = Path(out)
    if out.exists():
        raise SystemExit(f'{out} exists; the plan freeze is never rewritten')
    rec = {'version': 'mav-plan-freeze-1', 'frozen_utc': datetime.now(timezone.utc).isoformat(), 'note': note,
           'files': {f: _sha(PKG / f) for f in plan_files()}, 'open_for_development': list(DEV_OPEN)}
    out.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({'plan_freeze': str(out), 'files': len(rec['files'])}))


def changed_since_plan(plan_freeze_path=None) -> list:
    rec = json.loads(Path(plan_freeze_path or PKG / 'PLAN_FREEZE.json').read_text())
    return sorted(f for f, h in rec['files'].items() if not (PKG / f).exists() or _sha(PKG / f) != h)


def check_amendments(changed: list) -> None:
    """Rules never change after the plan freeze; any other changed file must be logged in AMENDMENTS.md."""
    rules = [f for f in changed if f in RULE_FILES]
    if rules:
        raise SystemExit(f'analysis rules changed after the plan freeze: {rules} (needs a new plan version)')
    log = (PKG / 'AMENDMENTS.md').read_text() if (PKG / 'AMENDMENTS.md').exists() else ''
    missing = [f for f in changed if f not in log]
    if missing:
        raise SystemExit(f'files changed after the plan freeze without an AMENDMENTS.md entry: {missing}')


def freeze(out, decoding, sample):
    out = Path(out)
    if out.exists():
        raise SystemExit(f'{out} exists; a protocol record is never rewritten (a change needs a new version)')
    for s in sample:
        if 'key_' in Path(s).name and 'sealed' in Path(s).name:
            raise SystemExit('sealed keys are never part of the protocol record')
    from . import plan as PL
    from . import prompts as P
    changed = changed_since_plan()
    check_amendments(changed)
    dec = {}
    for d in decoding:
        cfg = json.loads(Path(d).read_text())
        if cfg['model'] not in PL.READERS or cfg.get('revision') != PL.READERS[cfg['model']]['revision']:
            raise SystemExit(f'{d}: model / revision not in the approved reader list')
        dec[cfg['model']] = {'path': str(Path(d).resolve()), 'sha256': hashlib.sha256(
            json.dumps(cfg, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest(), 'config': cfg}
    rec = {'version': 'mav-protocol-1', 'frozen_utc': datetime.now(timezone.utc).isoformat(), 'code': code_hashes(),
           'plan_freeze_sha256': _sha(PKG / 'PLAN_FREEZE.json'), 'changed_since_plan_freeze': changed,
           'prompts': P.prompt_hashes(), 'decoding': dec, 'gates': PL.GATES, 'escalation': PL.ESCALATION,
           'sample': {str(Path(s).resolve()): _sha(s) for s in sample},
           'statement': 'Frozen before any reader output on a real execution of the locked set was produced. '
                        'Readings are model-assisted, never human-established ground truth.'}
    out.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({'protocol': str(out), 'sha256': _sha(out)}))


def verify(protocol) -> list:
    rec = json.loads(Path(protocol).read_text())
    bad = [c for c, h in rec['code'].items() if not (PKG / c).exists() or _sha(PKG / c) != h]
    from . import prompts as P
    if P.prompt_hashes() != rec['prompts']:
        bad.append('prompt texts')
    for model, d in rec['decoding'].items():
        cfg = json.loads(Path(d['path']).read_text())
        if hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest() != d['sha256']:
            bad.append(f'decoding {model}')
    bad += [s for s, h in rec['sample'].items() if not Path(s).exists() or _sha(s) != h]
    return bad


def require(protocol, model=None, set_name='v3', check_reader=True):
    if not protocol or not Path(protocol).exists():
        raise SystemExit(f'reading / scoring the {set_name} set requires the frozen protocol record')
    bad = verify(protocol)
    if bad:
        raise SystemExit(f'protocol record does not match the current files: {bad}')
    if check_reader:
        q = Path(protocol).with_name('QUALIFICATION.json')
        if not q.exists():
            raise SystemExit('no qualification record: readers must pass the known-answer gate first')
        rec = json.loads(q.read_text())
        if not rec['qualified'].get(model):
            raise SystemExit(f'{model} did not pass the qualification gate; its {set_name} readings are not produced')


def qualify(protocol, results, readings):
    bad = verify(protocol)
    if bad:
        raise SystemExit(f'protocol record does not match: {bad}')
    q = Path(protocol).with_name('QUALIFICATION.json')
    if q.exists():
        raise SystemExit('qualification is one-shot; QUALIFICATION.json exists')
    prot = json.loads(Path(protocol).read_text())
    res = json.loads(Path(results).read_text())
    if res['subset'] != 'k1_qual':
        raise SystemExit('qualification uses the k1_qual subset only')
    qualified, prov = {}, {}
    for name, d in readings.items():
        run = json.loads((Path(d) / 'run_pass1.json').read_text())
        fz = json.loads((Path(d) / 'FREEZE_pass1.json').read_text())
        model = run['model']
        ok = (run['prompts_file_sha256'] == prot['code']['mav/prompts.py']
              and run['decoding_sha256'] == prot['decoding'][model]['sha256']
              and fz['readings_sha256'] == _sha(Path(d) / 'readings_pass1.jsonl.gz')
              and run['started_utc'] > prot['frozen_utc'])
        if not ok:
            raise SystemExit(f'{name}: qualification readings were not produced under the frozen protocol')
        qualified[model] = bool(res['readers'][name]['gates']['all'].get('qualified'))
        prov[model] = {'readings_sha256': fz['readings_sha256'], 'run_started_utc': run['started_utc']}
    rec = {'qualified': qualified, 'results_sha256': _sha(results), 'provenance': prov,
           'recorded_utc': datetime.now(timezone.utc).isoformat()}
    q.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps(rec, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--out', required=True)
    f.add_argument('--decoding', nargs='+', required=True)
    f.add_argument('--sample', nargs='+', required=True)
    pf = sub.add_parser('plan-freeze')
    pf.add_argument('--out', default=str(PKG / 'PLAN_FREEZE.json'))
    pf.add_argument('--note', required=True)
    v = sub.add_parser('verify')
    v.add_argument('--protocol', required=True)
    q = sub.add_parser('qualify')
    q.add_argument('--protocol', required=True)
    q.add_argument('--results', required=True)
    q.add_argument('--readings', nargs='+', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'plan-freeze':
        plan_freeze(a.out, a.note)
    elif a.cmd == 'freeze':
        freeze(a.out, a.decoding, a.sample)
    elif a.cmd == 'verify':
        bad = verify(a.protocol)
        print(json.dumps({'ok': not bad, 'mismatches': bad}))
        raise SystemExit(1 if bad else 0)
    else:
        qualify(a.protocol, a.results, dict(x.split('=', 1) for x in a.readings))


if __name__ == '__main__':
    main()
