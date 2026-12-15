"""Slurm layer (forecasting/slurm/): syntax and limits of every script, the time-guard shell path, the
resubmission loop, the CPU pool runner, the refit helper and a dry run of launch.sh with a FAKE sbatch
(nothing is ever submitted).  Shell only, CPU, seconds."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from forecasting.scripts import pilot as PL

SLURM_DIR = PL.PKG / 'slurm'
CHILD = r'''
import pathlib, signal, sys, time
ck, ready = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if ck.exists():
    sys.exit(0)                                   # resumed run: finishes
def stop(*_):
    ck.write_text('checkpoint')                   # "checkpoint at the next safe point"
    sys.exit(99)
signal.signal(signal.SIGUSR1, stop)
ready.write_text('ready')
time.sleep(60)
sys.exit(1)
'''


def _bash(script, env_extra, tmp_path, timeout=120):
    env = dict(os.environ, FC_REPO=str(PL.REPO), FC_LOGS=str(tmp_path / 'logs'), FC_REQUEUE='0',
               PYTHONDONTWRITEBYTECODE='1', **env_extra)
    env.pop('SLURM_JOB_ID', None)
    return subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True, timeout=timeout)


def test_slurm_scripts_syntax_and_two_hour_limits():
    scripts = sorted(SLURM_DIR.glob('*.sbatch')) + sorted(SLURM_DIR.glob('*.sh'))
    for p in scripts:
        assert subprocess.run(['bash', '-n', str(p)]).returncode == 0, p
        text = p.read_text()
        # house style: variables through the submitting environment, never --export=ALL,VAR=... examples
        assert '--export=ALL,' not in text, p
    for name in ('embed_interactive', 'train_interactive', 'hpo_interactive', 'pilot_interactive', 'eval'):
        text = (SLURM_DIR / f'{name}.sbatch').read_text()
        assert '#SBATCH --partition=ghx4-interactive' in text, name
        t = [l for l in text.splitlines() if l.startswith('#SBATCH --time=')][0].split('=')[1]
        h, m, s = (int(x) for x in t.split(':'))
        assert h * 3600 + m * 60 + s <= 7200, name
        assert '#SBATCH --signal=B:USR1@300' in text and 'fc_finish' in text and 'common.sh' in text, name
    for name in ('hpo_array', 'embed_array', 'embed_collect', 'train', 'run_module', 'pool', 'refit_array',
                 'cpu_stages'):
        text = (SLURM_DIR / f'{name}.sbatch').read_text()
        assert 'common.sh' in text and 'fc_finish' in text and '--signal=B:USR1@300' in text, name
    # every job requests one GPU; the CPU-packing jobs take the whole 1-GPU billing envelope (MAX_TRES)
    for p in SLURM_DIR.glob('*.sbatch'):
        assert '#SBATCH --gpus-per-node=1' in p.read_text(), p
    for name in ('pool', 'cpu_stages', 'pilot_interactive'):
        text = (SLURM_DIR / f'{name}.sbatch').read_text()
        assert '#SBATCH --cpus-per-task=72' in text and '#SBATCH --mem=110G' in text, name
    # no hard-coded trial counts left (they come from the method configs)
    for name in ('hpo_array.sbatch', 'hpo_interactive.sbatch', 'launch.sh'):
        text = (SLURM_DIR / name).read_text()
        assert '0-19' not in text and 'seq -s \' \' 0 19' not in text and 'N_TRIALS:-20' not in text, name


def test_time_guard_shell_path_checkpoints_and_resumes(tmp_path):
    """common.sh: USR1 to the batch shell is forwarded to the Python child, which checkpoints and
    exits 99; fc_finish passes 99 on (FC_REQUEUE=0); the same command then finishes."""
    (tmp_path / 'child.py').write_text(CHILD)
    ck, ready = tmp_path / 'ckpt', tmp_path / 'ready'
    script = f'''
source "{SLURM_DIR / 'common.sh'}"
( while [ ! -f "{ready}" ]; do sleep 0.1; done; kill -USR1 $$ ) &
fc_run_guarded "{sys.executable}" "{tmp_path / 'child.py'}" "{ck}" "{ready}"
fc_finish $?
'''
    r = _bash(script, {}, tmp_path)
    assert r.returncode == 99, r.stdout + r.stderr
    assert ck.read_text() == 'checkpoint' and '[time-guard]' in r.stdout
    r2 = _bash(script.replace('( while', '# ( while'), {}, tmp_path)      # resubmitted: no signal
    assert r2.returncode == 0, r2.stdout + r2.stderr
    r3 = _bash(f'source "{SLURM_DIR / "common.sh"}"; SLURM_JOB_END_TIME=$(( $(date +%s) + 3600 )) fc_seconds_left',
               {}, tmp_path)
    assert r3.returncode == 0 and 3500 < int(r3.stdout.strip()) <= 3600


def test_resubmit_loop_with_fake_sbatch(tmp_path):
    """slurm/resubmit_until_done.sh: resubmits while the job exits 99 (or times out), stops at 0
    or at a non-resumable failure; every submission sees FC_REQUEUE=0."""
    def fake(codes, states):
        (tmp_path / 'n').write_text('0')
        sb = tmp_path / 'sbatch'
        sb.write_text(f'''#!/bin/bash
n=$(( $(cat {tmp_path / 'n'}) + 1 )); echo $n > {tmp_path / 'n'}
echo "$FC_REQUEUE $*" >> {tmp_path / 'calls'}
codes=({' '.join(map(str, codes))}); echo $(( 1000 + n )); exit ${{codes[$((n-1))]}}
''')
        sa = tmp_path / 'sacct'
        sa.write_text(f'''#!/bin/bash
n=$(cat {tmp_path / 'n'}); states=({' '.join(states)}); echo ${{states[$((n-1))]}}
''')
        sb.chmod(0o755)
        sa.chmod(0o755)
        return {'SBATCH': str(sb), 'SACCT': str(sa)}
    loop = SLURM_DIR / 'resubmit_until_done.sh'
    r = _bash(f'bash {loop} -n 5 -s 0 -- x.sbatch', fake([99, 99, 0], ['FAILED', 'FAILED', 'COMPLETED']), tmp_path)
    assert r.returncode == 0 and (tmp_path / 'n').read_text().strip() == '3', r.stdout + r.stderr
    calls = (tmp_path / 'calls').read_text().splitlines()
    assert all(c.startswith('0 --parsable --wait x.sbatch') for c in calls)
    (tmp_path / 'calls').unlink()
    r = _bash(f'bash {loop} -n 5 -s 0 -- x.sbatch', fake([1, 0], ['TIMEOUT', 'COMPLETED']), tmp_path)
    assert r.returncode == 0 and (tmp_path / 'n').read_text().strip() == '2'
    r = _bash(f'bash {loop} -n 5 -s 0 -- x.sbatch', fake([2, 0], ['FAILED', 'COMPLETED']), tmp_path)
    assert r.returncode == 2 and (tmp_path / 'n').read_text().strip() == '1'
    r = _bash(f'bash {loop} -n 2 -s 0 -- x.sbatch', fake([99, 99, 99], ['FAILED'] * 3), tmp_path)
    assert r.returncode == 99 and (tmp_path / 'n').read_text().strip() == '2'


POOL_CHILD = r'''
import os, pathlib, signal, sys, time
d, k, dur = pathlib.Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
def stop(*_):
    (d / f'{k}.stopped').write_text('x'); sys.exit(99)
signal.signal(signal.SIGUSR1, stop)
(d / f'{k}.start').write_text(repr(time.time()))
time.sleep(dur)
(d / f'{k}.end').write_text(repr(time.time()))
'''


def _pool_file(tmp_path, n, dur, extra=()):
    (tmp_path / 'c.py').write_text(POOL_CHILD)
    out = tmp_path / 'o'
    out.mkdir(exist_ok=True)
    lines = ['# comment line', ''] + [f'{sys.executable} {tmp_path / "c.py"} {out} {i} {dur}' for i in range(n)]
    lines += list(extra)
    (tmp_path / 'pool.txt').write_text('\n'.join(lines) + '\n')
    return out


def test_pool_runner_concurrency_markers_and_resume(tmp_path):
    out = _pool_file(tmp_path, 5, 0.6)
    run = f'source "{SLURM_DIR / "common.sh"}"; fc_run_pool 2 {tmp_path / "pool.txt"} {tmp_path / "done"}; echo rc=$?'
    r = _bash(run, {}, tmp_path)
    assert 'rc=0' in r.stdout, r.stdout + r.stderr
    iv = [(float((out / f'{i}.start').read_text()), float((out / f'{i}.end').read_text())) for i in range(5)]
    for t in sorted(s for s, _ in iv):                                    # never more than K=2 at once
        assert sum(1 for s, e in iv if s <= t < e) <= 2
    assert len(list((tmp_path / 'done').iterdir())) == 5
    for p in out.glob('*.start'):
        p.unlink()
    r = _bash(run, {}, tmp_path)                                         # second run: everything skipped
    assert 'rc=0' in r.stdout and not list(out.glob('*.start'))
    # a failing line: the others still run, the pool returns its code (not resumable)
    out = _pool_file(tmp_path, 2, 0.1, extra=['bash -c "exit 3"'])
    r = _bash(f'source "{SLURM_DIR / "common.sh"}"; fc_run_pool 3 {tmp_path / "pool.txt"} {tmp_path / "done3"}; '
              'echo rc=$?', {}, tmp_path)
    assert 'rc=3' in r.stdout and len(list((tmp_path / 'done3').iterdir())) == 2


def test_pool_runner_sharding_counts(tmp_path):
    _pool_file(tmp_path, 6, 0.05)
    lines = (tmp_path / 'pool.txt').read_text().splitlines()
    for task in (0, 1):
        d = tmp_path / f'd{task}'
        r = _bash(f'source "{SLURM_DIR / "common.sh"}"; fc_run_pool 3 {tmp_path / "pool.txt"} {d} {task} 2; echo rc=$?',
                  {}, tmp_path)
        assert 'rc=0' in r.stdout, r.stdout + r.stderr
        want = [i for i, l in enumerate(lines) if l.strip() and not l.startswith('#') and i % 2 == task]
        assert len(list(d.iterdir())) == len(want), task


def test_pool_runner_time_guard_is_resumable(tmp_path):
    out = _pool_file(tmp_path, 4, 30)
    run = (f'source "{SLURM_DIR / "common.sh"}"; '
           f'( while [ ! -f {out}/1.start ]; do sleep 0.1; done; sleep 0.3; kill -USR1 $$ ) & '
           f'fc_run_pool 2 {tmp_path / "pool.txt"} {tmp_path / "done"}; rc=$?; fc_finish $rc')
    t0 = time.time()
    r = _bash(run, {}, tmp_path, timeout=60)
    assert r.returncode == 99, r.stdout + r.stderr                       # resumable
    assert time.time() - t0 < 25                                          # children stopped, not waited out
    assert (out / '0.stopped').exists() and (out / '1.stopped').exists() and not (out / '2.start').exists()
    assert not list((tmp_path / 'done').iterdir())


def test_lib_reads_trial_counts_and_refit_specs_from_the_configs(tmp_path):
    from forecasting.scripts import train as T
    cfgs = ['prophunter', 'rgcn', 'xgboost_content', 'position_control']
    script = f'source "{SLURM_DIR / "lib.sh"}"; ' + '; '.join(
        f'echo {m} $(fc_n_trials forecasting/configs/{m}.yaml)' for m in cfgs)
    r = subprocess.run(['bash', '-c', script], cwd=PL.REPO, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    got = dict(l.split() for l in r.stdout.splitlines())
    for m in cfgs:
        _, flat, _ = T.load_method_config(T.PKG / 'configs' / f'{m}.yaml')
        assert int(got[m]) == len(T.trial_configs(flat, None, False)), (m, r.stderr)
    assert got['prophunter'] == '8' and got['xgboost_content'] == '20' and got['position_control'] == '1'
    spec = lambda *a: subprocess.run(['bash', '-c', f'source "{SLURM_DIR / "lib.sh"}"; fc_refit_specs ' + ' '.join(a)],  # noqa: E731
                                     cwd=PL.REPO, capture_output=True, text=True, timeout=60).stdout.split()
    assert spec('rgcn', 'forecasting/configs/rgcn.yaml', 'full', 'no_content,no_temporal_scalars') == \
        ['select', 'ablation:no_content', 'ablation:no_temporal_scalars', 'seed:1', 'seed:2', 'seed:3', 'seed:4']
    # select + 10 ablations + 4 claim-bearing ablations x 2 more seeds (approved 2026-12-14) + 4 seeds
    assert len(spec('prophunter', 'forecasting/configs/prophunter.yaml', 'full', 'all')) == 1 + 10 + 8 + 4
    assert spec('structural', 'forecasting/configs/structural.yaml', 'full', "''") == ['select']   # deterministic
    assert spec('xgboost', 'forecasting/configs/xgboost.yaml', 'select', "''") == ['select']


def test_refit_one_uses_its_own_run_dir(tmp_path):
    fake = tmp_path / 'py'
    fake.write_text('#!/bin/bash\necho "$@" > "$FAKE_OUT"\n')
    fake.chmod(0o755)
    R = tmp_path / 'run'
    (R / 'trials').mkdir(parents=True)
    (R / 'trials_plan.json').write_text('{}')
    env = {'FC_PY': str(fake), 'FAKE_OUT': str(tmp_path / 'args')}
    one = SLURM_DIR / 'refit_one.sh'
    r = _bash(f'bash {one} ablation:no_content cfg.yaml {R} --profile final', env, tmp_path)
    assert r.returncode == 0, r.stderr
    args = (tmp_path / 'args').read_text().split()
    d = R / 'refits' / 'ablation_no_content'
    assert args[args.index('--run-dir') + 1] == str(d) and args[args.index('--ablations') + 1] == 'no_content'
    assert '--select' in args and '--resume' in args and args[-2:] == ['--profile', 'final']
    assert (d / 'trials').resolve() == (R / 'trials').resolve() and (d / 'trials_plan.json').is_symlink()
    r = _bash(f'bash {one} seed:3 cfg.yaml {R}', env, tmp_path)
    args = (tmp_path / 'args').read_text().split()
    assert args[args.index('--refit-seeds') + 1] == '3' and args[args.index('--run-dir') + 1] == str(R / 'refits' / 'seed_3')
    r = _bash(f'bash {one} select cfg.yaml {R}', env, tmp_path)
    args = (tmp_path / 'args').read_text().split()
    assert args[args.index('--run-dir') + 1] == str(R) and '--ablations' not in args
    assert _bash(f'bash {one} bogus cfg.yaml {R}', env, tmp_path).returncode == 2
    assert _bash(f'bash {one} seed:1 cfg.yaml {tmp_path / "nohpo"}', env, tmp_path).returncode == 2


def test_launch_dry_run_with_fake_sbatch(tmp_path):
    """launch.sh with a fake sbatch on PATH: array sizes from the configs, refit arrays, classical and
    evaluation pools, dependencies; every value through the environment (no --export)."""
    from forecasting.scripts import train as T
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    (bindir / 'sbatch').write_text('''#!/bin/bash
n=$(( $(cat "$FAKE_DIR/n" 2>/dev/null || echo 1000) + 1 )); echo $n > "$FAKE_DIR/n"
printf '%s|%s|%s|%s|%s|%s|%s\\n' "$n" "$*" "${CONFIG:-}" "${REFITS:-}" "${POOL_FILE:-}" "${POOL_K:-}" "${TRAIN_ARGS:-}" >> "$FAKE_DIR/calls"
echo $n
''')
    (bindir / 'sbatch').chmod(0o755)
    env = dict(os.environ, PATH=f'{bindir}:{os.environ["PATH"]}', FAKE_DIR=str(tmp_path), FC_WORK_DIR=str(tmp_path / 'fc'),
               PYTHONDONTWRITEBYTECODE='1')
    script = '''set -u
source forecasting/slurm/launch.sh final
launch_setting m2_event_id $SPLITS/in_distribution__seed0.json "" full || exit 7
AFTER=$FC_LAST_JOBS evaluate_setting m2_event_id $SPLITS/in_distribution__seed0.json "" full || exit 8
echo "LAST=$FC_LAST_JOBS"
'''
    r = subprocess.run(['bash', '-c', script], cwd=PL.REPO, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = [c.split('|') for c in (tmp_path / 'calls').read_text().splitlines()]
    assert all('--export' not in c[1] for c in calls)
    by_cfg = {}
    for c in calls:
        if 'hpo_array.sbatch' in c[1]:
            m = Path(c[2]).stem
            _, flat, _ = T.load_method_config(T.PKG / 'configs' / f'{m}.yaml')
            n = len(T.trial_configs(flat, None, True))
            assert f'--array=0-{n - 1}%4' in c[1], c
            assert ('--content-config' in c[6]) and '--split-manifest' in c[6]
            by_cfg[m] = c[0]
        if 'refit_array.sbatch' in c[1]:
            m = Path(c[2]).stem
            k = len(c[3].split())
            assert f'--array=0-{k - 1}' in c[1] and f'--dependency=afterok:{by_cfg[m]}' in c[1], c
            # PropHunter: select + 7 ablations + 8 claim-bearing ablation seeds + 4 seeds; GRU / DyGFormer: + no_content
            assert k == {'prophunter': 20, 'gru': 6, 'dygformer': 6}[m]
    assert sorted(by_cfg) == sorted(('prophunter', 'gru', 'dygformer'))      # R-GCN optional (2026-12-14)
    pools = [c for c in calls if 'pool.sbatch' in c[1]]
    assert len(pools) == 3                                              # classical HPO, classical refits, evaluation
    hpo = Path(pools[0][4]).read_text().splitlines()
    roster = ('structural xgboost_content xgboost telemetry_xgb telemetry_xgb_notime independent_cascade '
              'independent_cascade_content independent_cascade_position independent_cascade_content_position '
              'position_control position_control_trel').split()                 # slurm/launch.sh (2026-12-14)
    want = sum(len(T.trial_configs(T.load_method_config(T.PKG / 'configs' / f'{m}.yaml')[1], None, False))
               for m in roster)
    assert len(hpo) == want == 9 * 20 + 2
    assert all('--trial-index' in l and l.startswith('$FC_PY ') for l in hpo)
    assert '--array=0-1' in pools[0][1] and f'--dependency=afterok:{pools[0][0]}' in pools[1][1]
    refits = Path(pools[1][4]).read_text().splitlines()
    # select per config + 4 seeds (seeded configs) + 16 xgboost_content feature-group ablations
    assert len(refits) == 59 and all(l.startswith('bash forecasting/slurm/refit_one.sh ') for l in refits)
    ev = Path(pools[2][4]).read_text().splitlines()
    # one report per prediction set: neural 20 + 6 + 6, classical 59 (the 2026-12-13 pilot projection counted 72
    # reports for the former roster; it is historical and no longer equals the launch plan)
    assert len(ev) == 20 + 6 + 6 + 59
    last = r.stdout.strip().splitlines()[-1].split('=')[1].split(':')
    assert f'--dependency=afterok:{":".join(last)}' in pools[2][1]
    assert int(pools[0][5]) * 4 <= 72 and int(pools[2][5]) >= 1


def plan_stats():
    return {'n_events': 100, 'by': {'family': {'a': {'events': 50}, 'b': {'events': 50}},
                                    'topology': {'t': {'events': 100}}, 'condition': {'perturbed': {'events': 60}},
                                    'lep': {'L1': {'events': 30}, 'L2': {'events': 30}, 'benign': {'events': 40}}}}


@pytest.mark.parametrize('name', ['cpu_stages.sbatch'])
def test_cpu_stages_chain_order_and_markers(tmp_path, name):
    """cpu_stages.sbatch chain mode with stand-in steps: export -> audit -> cache -> splits in order,
    one DONE marker per step, a re-run skips finished steps."""
    text = (SLURM_DIR / name).read_text()
    i = [text.index(f'            {s})') for s in ('export', 'audit', 'cache', 'splits')]
    assert i == sorted(i)
    assert 'CPU_STAGES="${CPU_STAGES:-export audit cache splits}"' in text
    fake = tmp_path / 'py'
    fake.write_text('#!/bin/bash\necho "$@" >> "$FAKE_OUT"\n')
    fake.chmod(0o755)
    env = {'FC_PY': str(fake), 'FAKE_OUT': str(tmp_path / 'calls'), 'FC_CPU_CHAIN': '1',
           'CPU_STAGES': 'cache splits', 'MARK': str(tmp_path / 'mark'), 'FC_WORK': str(tmp_path),
           'PROFILE': 'p'}
    r = _bash(f'bash {SLURM_DIR / name}', env, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = (tmp_path / 'calls').read_text().splitlines()
    assert calls[0].startswith('-m forecasting.scripts.build_dataset --profile p')
    assert calls[1].startswith('-m forecasting.scripts.make_splits --profile p')
    assert (tmp_path / 'mark' / 'cache.DONE').exists() and (tmp_path / 'mark' / 'splits.DONE').exists()
    r = _bash(f'bash {SLURM_DIR / name}', env, tmp_path)
    assert r.returncode == 0 and len((tmp_path / 'calls').read_text().splitlines()) == 2
