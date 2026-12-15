"""Clean reproduction of the PUBLISHED m2d-0.9.0 code (the state the acceptance audit's clean
re-run measured), for the before / after comparison only.  The audited package is copied
unmodified into an isolated mirror under this stage's directory and executed there with its
own scratch; it reads the regenerated m2r / sensitivity-investigation outputs of the fable
stage (the same regeneration the published reproduce.sh performs).  Nothing it produces
enters the rc1 instrument."""
import os
import shutil
import subprocess
import sys

from m2d import build as B
from m2d import paths


def main(d, nproc):
    """Resumable: the mirror lives in $M2D_SCRATCH/ref090_work, keyed by the fable stage's key; a step
    is skipped only if its completion marker exists (written after the step succeeded)."""
    fk = B.require('fable')['key'][:16]
    work = paths.SCRATCH / 'ref090_work' / fk
    mir = work / 'mirror'
    scr = work / 'scratch'
    if not (work / 'READY').exists():
        if work.exists():
            shutil.rmtree(work)
        for sub in ('m2d', 'experiments', 'repro'):
            shutil.copytree(paths.PUB / sub, mir / sub)
        (mir / 'out').mkdir(parents=True)
        (mir / 'validation').mkdir()
        scr.mkdir()
        (scr / 'm2d_cache').mkdir()
        os.symlink(paths.FABLE_SCR, scr / 'fable')
        (work / 'READY').write_text('')
    env = dict(os.environ, M2D_REPO=str(paths.REPO), M2D_SCRATCH=str(scr), M2R_CACHE=str(scr / 'fable' / 'm2r_cache'),
               PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1')
    env.pop('M2D_OUT', None)
    log = open(work / 'log.txt', 'a')
    for step in (['e1_build_units.py', str(nproc)], ['e2_build_banks.py', str(nproc)], ['e3_controls.py', str(nproc)],
                 ['e4_search.py'], ['e9_compatibility.py', str(nproc)], ['e5_evaluate.py'], ['e6_diagnostics.py']):
        done = work / ('DONE_' + step[0])
        if done.exists():
            continue
        print('   published-code step', step[0], flush=True)
        subprocess.run([sys.executable, '-B', str(mir / 'experiments' / step[0])] + step[1:], check=True, cwd=str(mir),
                       env=env, stdout=log, stderr=subprocess.STDOUT)
        done.write_text('')
    out = d / 'out'
    out.mkdir()
    for f in ('calls_ledger.jsonl.gz', 'evaluation.json', 'diagnostics.json', 'controls.json', 'search.json',
              'witness_ledger.jsonl.gz', 'compatibility.json'):
        shutil.copy2(mir / 'out' / f, out / f)
    shutil.rmtree(work)
