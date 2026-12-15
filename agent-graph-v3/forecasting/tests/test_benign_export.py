"""Resumable benign export: shards, atomic persistence, resume across allocations, self-checks,
plan protection and the time guard -- with a MOCKED m2d engine (synthetic rows stand in for
``decide`` + ``flags_and_witnesses``; no m2d data is loaded).  The real package is touched only by
the login-safe ``--preflight`` (subprocess; stamp / code hashes, no data)."""
import collections
import gzip
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from forecasting.labels import export_benign_pseudotargets as X
from forecasting.labels import ledgers as L
from forecasting.labels import m2d_bridge as MB
from forecasting.labels.synthetic_ledgers import synthetic_ledgers
from forecasting.synthetic import synthetic_corpus

REPO = Path(__file__).resolve().parents[2]
SLURM = REPO / 'forecasting' / 'slurm'


@pytest.fixture(scope='module')
def led():
    led = synthetic_ledgers(synthetic_corpus(n_fixtures_per_family=2, seed=21, n_benign=4), seed=6)
    seen, rows = set(), []
    for r in led['benign']:                       # m2d: one row per (execution, template, rotation)
        k = (r['trace_id'], r['template'], r['rotation'])
        if k not in seen:
            seen.add(k)
            rows.append(r)
    led['benign'] = rows
    return led


class FakeEngine:
    """Mocked frozen run: frame rows = synthetic benign export rows (in a scrambled frame order);
    ``rows_for`` plays decide + flags_and_witnesses (returns numpy scalars like m2d may)."""

    def __init__(self, led, stop=None, stop_after_calls=None, write_into=None, code='c1'):
        self.led = led
        order = sorted(range(len(led['benign'])), key=lambda i: (i * 7919) % len(led['benign']))
        self.frame = {rid: led['benign'][i] for rid, i in enumerate(order)}
        self.calls = 0
        self.stop, self.stop_after_calls, self.write_into, self.code = stop, stop_after_calls, write_into, code

    def benign_rids(self):
        return sorted(self.frame)

    def provenance(self):
        return {'pkg': '/fake/pkg', 'scratch': '/fake/scratch', 'stage_keys': {'frame': 'f1', 'banks': 'b1'},
                'm2d_code_digest': self.code, 'm2d_version_recorded_only': 'fake'}

    def target_calls(self):
        return {r['trace_id']: r['call'] for r in self.led['calls']}

    def target_templates(self):
        return sorted(({'trace_id': r['trace_id'], 'family': r['family'], 'topology': r['topology'],
                        'template_key': 'T'} for r in self.led['calls']), key=lambda r: r['trace_id'])

    def rows_for(self, rids):
        self.calls += 1
        if self.write_into:
            (Path(self.write_into) / 'stages' / 'frame' / 'frame.json.gz').write_bytes(b'tampered')
        out = []
        for rid in rids:
            r = dict(self.frame[rid])
            r['threshold_m'] = np.float64(r['threshold_m'])
            r['designated_unit'] = np.bool_(r['designated_unit'])
            out.append(r)
        if self.stop is not None and self.stop_after_calls and self.calls >= self.stop_after_calls:
            self.stop.request('test: simulated SIGUSR1 during a shard')
        return out


def frozen_dir(tmp, led, flip=False):
    d = Path(tmp) / 'frozen_out'
    d.mkdir(parents=True, exist_ok=True)
    calls = [dict(r) for r in led['calls']]
    if flip:
        calls[0]['call'] = 'negative' if calls[0]['call'] != 'negative' else 'positive'
    MB.write_jsonl_gz(d / 'calls_ledger.jsonl.gz', calls)
    units = [r for r in led['benign'] if r['designated_unit']]
    k = sum(r['call'] == 'positive' for r in units)
    (d / 'evaluation.json').write_text(json.dumps({'per_dimension': {'union': {'benign_all_units': {'k': k, 'n': len(units)}}}}))
    return d


def run(engine, out, fz, **kw):
    kw.setdefault('shard_size', 7)
    return X.run_export(engine, out, fz, log=lambda *a: None, **kw)


def test_uninterrupted_export_is_complete_and_valid(tmp_path, led):
    fz = frozen_dir(tmp_path, led)
    eng = FakeEngine(led)
    assert run(eng, tmp_path / 'a', fz) == X.EXIT_OK
    n = len(led['benign'])
    assert eng.calls == -(-n // 7)
    man = json.loads((tmp_path / 'a' / X.MANIFEST_NAME).read_text())
    assert man['status'] == 'complete' and man['self_checks_passed'] and man['rows'] == n
    assert man['self_checks']['target_calls_vs_frozen_ledger']['mismatched'] == 0
    u = man['self_checks']['designated_units_vs_evaluation_json']
    assert u['recomputed_k'] == u['published_k'] and u['recomputed_n'] == u['published_n']
    assert man['plan']['m2d_code_digest'] == 'c1' and man['pkg'] == '/fake/pkg' and man['allocations']
    back = L.load_benign_export(tmp_path / 'a' / X.FINAL_NAME)
    assert sum(len(v) for v in back.values()) == n
    rows = X.read_jsonl_gz(tmp_path / 'a' / X.FINAL_NAME)
    assert [X._row_key(r) for r in rows] == sorted(X._row_key(r) for r in led['benign'])
    assert all(isinstance(r['threshold_m'], float) and isinstance(r['designated_unit'], bool) for r in rows)
    assert (tmp_path / 'a' / X.TARGET_TEMPLATES_NAME).exists()
    # idempotent: a re-run of a complete export computes nothing
    eng2 = FakeEngine(led)
    assert run(eng2, tmp_path / 'a', fz) == X.EXIT_OK and eng2.calls == 0


def test_interrupted_export_resumes_and_is_byte_identical(tmp_path, led):
    fz = frozen_dir(tmp_path, led)
    assert run(FakeEngine(led), tmp_path / 'ref', fz) == X.EXIT_OK
    out = tmp_path / 'res'
    # allocation 1: two shards, then the allocation ends (resumable)
    e1 = FakeEngine(led)
    assert run(e1, out, fz, max_shards=2) == X.EXIT_RESUMABLE
    assert e1.calls == 2 and not (out / X.FINAL_NAME).exists()
    assert len(list((out / 'parts').glob('shard_*.json'))) == 2
    # allocation 2: SIGUSR1 arrives during the first shard -> that shard is kept, then exit 99
    stop = X.StopFlag()
    e2 = FakeEngine(led, stop=stop, stop_after_calls=1)
    assert run(e2, out, fz, stop=stop) == X.EXIT_RESUMABLE and e2.calls == 1
    assert len(list((out / 'parts').glob('shard_*.json'))) == 3
    # allocation 3: finishes the remaining shards only
    e3 = FakeEngine(led)
    assert run(e3, out, fz) == X.EXIT_OK
    n_shards = -(-len(led['benign']) // 7)
    assert e3.calls == n_shards - 3
    assert (out / X.FINAL_NAME).read_bytes() == (tmp_path / 'ref' / X.FINAL_NAME).read_bytes()
    assert (out / X.TARGET_TEMPLATES_NAME).read_bytes() == (tmp_path / 'ref' / X.TARGET_TEMPLATES_NAME).read_bytes()
    man = json.loads((out / X.MANIFEST_NAME).read_text())
    assert [a['event'] for a in man['allocations']].count('start') == 3


def test_time_budget_and_real_signal(tmp_path, led):
    fz = frozen_dir(tmp_path, led)
    stop = X.StopFlag(budget_seconds=0.0)
    e = FakeEngine(led)
    assert run(e, tmp_path / 'b', fz, stop=stop) == X.EXIT_RESUMABLE and e.calls == 0
    old = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        st = X.StopFlag().install()
        os.kill(os.getpid(), signal.SIGUSR1)
        assert st.should_stop() and 'SIGUSR1' in st.reason
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def test_corrupt_or_partial_shards_are_recomputed(tmp_path, led):
    fz = frozen_dir(tmp_path, led)
    out = tmp_path / 'c'
    assert run(FakeEngine(led), out, fz, max_shards=3) == X.EXIT_RESUMABLE
    d = out / 'parts' / 'shard_00001.jsonl.gz'
    d.write_bytes(d.read_bytes()[:-5])                               # truncated data file
    (out / 'parts' / '.shard_00004.jsonl.gz.tmp.123').write_bytes(b'junk')   # leftover of a killed write
    (out / 'parts' / 'shard_00002.json').unlink()                    # data without marker
    e = FakeEngine(led)
    assert run(e, out, fz) == X.EXIT_OK
    assert e.calls == -(-len(led['benign']) // 7) - 1                # only shard 0 was reusable
    assert (out / X.FINAL_NAME).exists()


def test_plan_mismatch_is_refused_unless_restart(tmp_path, led):
    fz = frozen_dir(tmp_path, led)
    out = tmp_path / 'd'
    assert run(FakeEngine(led), out, fz, max_shards=1) == X.EXIT_RESUMABLE
    assert run(FakeEngine(led, code='c2'), out, fz) == X.EXIT_REFUSED       # other code / run
    assert run(FakeEngine(led), out, fz, shard_size=9) == X.EXIT_REFUSED     # other sharding
    e = FakeEngine(led, code='c2')
    assert run(e, out, fz, restart=True) == X.EXIT_OK and e.calls == -(-len(led['benign']) // 7)


def test_self_check_failures(tmp_path, led):
    fz = frozen_dir(tmp_path / 'flip', led, flip=True)
    assert run(FakeEngine(led), tmp_path / 'e', fz) == X.EXIT_FAILED
    man = json.loads((tmp_path / 'e' / X.MANIFEST_NAME).read_text())
    assert man['status'] == 'self_checks_failed' and man['self_checks']['target_calls_vs_frozen_ledger']['mismatched'] == 1
    assert run(FakeEngine(led), tmp_path / 'f', fz, allow_mismatch=True) == X.EXIT_OK
    # a write into the frozen scratch during the export is detected
    scratch = tmp_path / 'scratch'
    (scratch / 'stages' / 'frame').mkdir(parents=True)
    (scratch / 'stages' / 'frame' / 'frame.json.gz').write_bytes(b'frozen')
    fz2 = frozen_dir(tmp_path / 'ok', led)
    assert run(FakeEngine(led, write_into=scratch), tmp_path / 'g', fz2, scratch=str(scratch)) == X.EXIT_FAILED
    man = json.loads((tmp_path / 'g' / X.MANIFEST_NAME).read_text())
    assert man['self_checks']['frozen_scratch_unchanged'] is False
    assert run(FakeEngine(led), tmp_path / 'h', fz2, scratch=str(scratch)) == X.EXIT_OK


def test_cli_guards(tmp_path, monkeypatch):
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    monkeypatch.setenv('PYTHONHASHSEED', '1')
    assert X.main(['--out-dir', str(tmp_path / 'o')]) == X.EXIT_REFUSED
    monkeypatch.setenv('PYTHONHASHSEED', '0')
    monkeypatch.delenv('FORECASTING_ALLOW_LOGIN_NODE', raising=False)
    assert X.main(['--out-dir', str(tmp_path / 'o')]) == X.EXIT_REFUSED          # login node
    monkeypatch.setenv('FORECASTING_ALLOW_LOGIN_NODE', '1')
    s = tmp_path / 'scr'
    (s / 'stages').mkdir(parents=True)
    assert X.main(['--scratch', str(s), '--out-dir', str(s / 'out')]) == X.EXIT_REFUSED   # inside the frozen scratch
    assert not (s / 'out').exists()


def test_helpers():
    assert X._plain({'a': np.float32(1.5), 'b': (np.int64(2), [np.bool_(True)]), 'c': np.array([1, 2])}) == \
        {'a': 1.5, 'b': [2, [True]], 'c': [1, 2]}
    assert X.plan_shards(list(range(10)), 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    with pytest.raises(ValueError):
        X.plan_shards([1], 0)


@pytest.mark.parametrize('name', ['export_benign_pseudotargets.sbatch', 'export_benign_pseudotargets_interactive.sbatch'])
def test_sbatch_scripts(name):
    p = SLURM / name
    assert subprocess.run(['bash', '-n', str(p)]).returncode == 0
    txt = p.read_text()
    for d in ('--account=biha-dtai-gh', '--gpus-per-node=1', '--signal=B:USR1@300', '--requeue', 'common.sh',
              'fc_run_guarded', 'fc_finish', 'PYTHONHASHSEED=0', '--out-dir'):
        assert d in txt, d
    if 'interactive' in name:
        assert '--partition=ghx4-interactive' in txt and '--time=02:00:00' in txt
    else:
        assert '--partition=ghx4' in txt


FROZEN_SCRATCH = Path('/work/nvme/biha/kdhande_m2d_rc1/freeze3/run1')


@pytest.mark.skipif(not (FROZEN_SCRATCH / 'stages').is_dir(), reason='frozen rc1 scratch unavailable')
def test_preflight_against_the_frozen_rc1_run():
    """Login-safe: imports the frozen package in a subprocess, compares stamps with the current code,
    loads no data and writes nothing."""
    before = sorted(os.listdir(FROZEN_SCRATCH / 'stages'))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, '-B', '-m', 'forecasting.labels.export_benign_pseudotargets', '--preflight',
                        '--scratch', str(FROZEN_SCRATCH)], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(r.stdout)
    assert res['used_stages_ok'] and res['wrote_nothing']
    assert all(not res['stages'][s]['code_changed'] for s in X.USED_STAGES)
    assert sorted(os.listdir(FROZEN_SCRATCH / 'stages')) == before
