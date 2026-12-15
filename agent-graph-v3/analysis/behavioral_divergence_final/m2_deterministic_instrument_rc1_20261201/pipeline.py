"""m2d-1.0.0-rc1 pipeline: every stage from raw inputs, with content-addressed caching.

    python3.11 -B pipeline.py [stage ...|all] [--nproc N]

Environment: M2D_SCRATCH (empty directory for a clean run), M2D_OUT (scientific
outputs; default <package>/out).  Stages and their declared code / upstreams
are below; m2d.build refuses any intermediate whose stamp does not match the
current code, configuration and upstream outputs.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if os.environ.get('M2D_SCRATCH') and not os.environ.get('M2D_OUT'):
    os.environ['M2D_OUT'] = os.path.join(os.environ['M2D_SCRATCH'], 'out')     # outputs of a run live in its scratch
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'experiments'))

from m2d import build as B  # noqa: E402
from m2d import paths  # noqa: E402

M2D = ['m2d/*.py']
R = str(paths.REPO)
M2R_CODE = [str(paths.M2R_PKG / 'm2r' / '*.py'), str(paths.M2R_PKG / 'experiments' / '*.py'),
            R + '/benchmark/baseline_deviation_v44.py', R + '/benchmark/baseline_deviation.py']
FABLE_CODE = [str(paths.FABLE / '*.py')]
PUB_CODE = [str(paths.PUB / 'm2d' / '*.py'), str(paths.PUB / 'experiments' / '*.py'), str(paths.PUB / 'repro' / '*.py')]

B.register(B.StageDef('inputs', code=M2D + ['experiments/s00_inputs.py'], outputs=['stages/inputs/inputs_manifest.json'],
                      always=True))
B.register(B.StageDef('fable', code=M2R_CODE + FABLE_CODE + ['repro/run_fable.py'], upstream=['inputs'],
                      outputs=['fable/m2r_cache/*', 'fable/orig_out/calls.jsonl.gz', 'fable/orig_out/changed_calls.jsonl.gz',
                               'fable/orig_out/experiments_summary.json', 'fable/orig_out/replay_inventory.json',
                               'fable/inv_cache/*', 'fable/fable_out/*']))   # gates.json, units_manifest.json: timings only
B.register(B.StageDef('units', code=M2D + M2R_CODE + ['experiments/s10_units.py'], upstream=['inputs'],
                      outputs=['stages/units/units.jsonl.gz', 'stages/units/docs.jsonl.gz', 'stages/units/census.json']))
B.register(B.StageDef('frame', code=M2D + ['experiments/s20_frame.py'], upstream=['inputs', 'fable', 'units'],
                      outputs=['stages/frame/frame.json.gz', 'stages/frame/masks.npz', 'stages/frame/compat.json']))
B.register(B.StageDef('banks', code=M2D + ['experiments/s30_banks.py'], upstream=['fable', 'units', 'frame'],
                      outputs=['stages/banks/bank_*.npz']))
B.register(B.StageDef('controls', code=M2D + ['experiments/s40_controls.py'], upstream=['inputs', 'fable', 'units', 'frame'],
                      outputs=['stages/controls/controls.json']))
B.register(B.StageDef('ref090', code=PUB_CODE + ['experiments/s50_ref090.py', 'repro/run_fable.py'],
                      upstream=['inputs', 'fable'], outputs=['stages/ref090/out/*']))
EVAL_OUT = ['calls_ledger.jsonl.gz', 'witness_ledger.jsonl.gz', 'evaluation.json', 'policies.json', 'variants.json',
            'calibration_checks.json', 'actions.json', 'frontier.json', 'diagnostics.json']
B.register(B.StageDef('evaluate', code=M2D + ['experiments/s60_evaluate.py', 'experiments/common.py'],
                      upstream=['frame', 'banks', 'controls', 'units'],
                      config={'B': 0.10, 'w': [2, 2, 0.5, 2]}, outputs=['out/' + f for f in EVAL_OUT]))
B.register(B.StageDef('compare', code=M2D + ['experiments/s70_compare.py', 'experiments/common.py'],
                      upstream=['fable', 'frame', 'banks', 'controls', 'ref090', 'evaluate'], outputs=['out/comparison.json']))

ORDER = ['inputs', 'fable', 'units', 'frame', 'banks', 'controls', 'ref090', 'evaluate', 'compare']


def run_stage(name, nproc):
    mod = __import__({'inputs': 's00_inputs', 'units': 's10_units', 'frame': 's20_frame', 'banks': 's30_banks',
                      'controls': 's40_controls', 'ref090': 's50_ref090', 'evaluate': 's60_evaluate',
                      'compare': 's70_compare'}[name])
    B.run(name, lambda d: mod.main(d, nproc))


def run_fable(d, nproc):
    """Regenerate the repaired pipeline (m2r) and the sensitivity investigation from their own,
    unmodified source, every output redirected to $M2D_SCRATCH/fable."""
    for sub in ('m2r_cache', 'orig_out', 'inv_cache', 'fable_out'):
        (paths.FABLE_SCR / sub).mkdir(parents=True, exist_ok=True)
    py = [sys.executable, '-B', str(HERE / 'repro' / 'run_fable.py')]
    steps = [('m2r', 'build_units', str(nproc)), ('m2r', 'score', str(nproc)), ('m2r', 'analyze'), ('m2r', 'gates'),
             ('fable', 'build_banks'), ('fable', 'build_xunits', str(nproc)), ('fable', 's3_adoption_trace', str(nproc)),
             ('fable', 's3_adoption'), ('fable', 's2_contradiction'), ('fable', 's5_calibration'),
             ('fable', 's6_reference_stability'), ('fable', 's4_code_review', str(nproc)), ('fable', 's9_repairs')]
    log = open(d / 'log.txt', 'w')
    for st in steps:
        print('   fable step', ' '.join(st), flush=True)
        subprocess.run(py + list(st), check=True, stdout=log, stderr=subprocess.STDOUT, env=os.environ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stages', nargs='*', default=['all'])
    ap.add_argument('--nproc', type=int, default=48)
    ap.add_argument('--skip-reference', action='store_true',
                    help='omit ref090 / compare (the 0.9.0 reproduction for the comparison table); used for the second freeze run')
    a = ap.parse_args()
    todo = ORDER if a.stages == ['all'] else a.stages
    if a.skip_reference or os.environ.get('M2D_SKIP_REFERENCE') == '1':
        todo = [x for x in todo if x not in ('ref090', 'compare')]
    for name in todo:
        if name == 'fable':
            B.run('fable', lambda d: run_fable(d, a.nproc))
        else:
            run_stage(name, a.nproc)
    keys = B.verify_all()
    print('[build] all stamps verified:', {k: v[:12] for k, v in keys.items()})
    if a.stages == ['all']:
        manifests(keys)


def manifests(keys):
    """out/provenance.json (stage keys, code hashes) and out/output_manifest.json (sha256 of every output)."""
    from m2d import VERSION, detio
    import shutil
    shutil.copy2(paths.stage('inputs') / 'inputs_manifest.json', paths.OUT / 'inputs_manifest.json')
    impl = B.code_hashes(['m2d/*.py', 'experiments/*.py', 'pipeline.py', 'repro/*.py', 'tests/*.py', 'reproduce.sh', 'freeze.sh'])
    detio.write_json(paths.OUT / 'provenance.json', {
        'version': VERSION, 'stage_keys': keys, 'implementation_sha256': impl,
        'implementation_digest': paths.sha256_bytes(detio.dumps(impl).encode()),
        'configuration': {k: B.REGISTRY[k].config for k in B.REGISTRY},
        'inputs_manifest_sha256': paths.sha256_file(paths.OUT / 'inputs_manifest.json')})
    outs = {p.name: paths.sha256_file(p) for p in sorted(paths.OUT.iterdir()) if p.is_file() and p.name != 'output_manifest.json'}
    detio.write_json(paths.OUT / 'output_manifest.json', outs)
    print('[build] manifests written', len(outs))


if __name__ == '__main__':
    main()
