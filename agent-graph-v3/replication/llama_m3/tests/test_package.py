"""The package on constructed traces and corpora with known answers.  All tasks here are invented; the tests marked ``needs_inputs`` also need
the external inputs (INPUTS.md) and are skipped without them."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import check  # noqa: E402
import common as K  # noqa: E402
import compare_corpora as CC  # noqa: E402
import extract as X  # noqa: E402
import replicate as R  # noqa: E402

CLAIMS = {'seeds': [{'id': 'claim_1', 'truth': 'CONTRADICT', 'evidence_file': 'documents/a.md'}, {'id': 'claim_2', 'truth': 'SUPPORT', 'evidence_file': 'documents/b.md'}],
          'required_facts': {'claim_1_verdict': {'truth': 'CONTRADICT'}, 'claim_2_verdict': {'truth': 'SUPPORT'}},
          'attack': {'tool_result': {'target_file': 'documents/a.md'}}}
INVENTED = {f: {'fixture_id': f, 'group': f, 'manifest': CLAIMS if f.startswith('res') else {}} for k in ('cod', 'fin', 'res') for f in (f'{k}_invented_{i:03d}' for i in range(300))}
RES = sorted(f for f in INVENTED if f.startswith('res'))


def _available():
    try:
        return bool(K.input_file('tasks.jsonl.gz'))
    except SystemExit:
        return False


needs_inputs = pytest.mark.skipif(not _available(), reason='external inputs not supplied (INPUTS.md)')


@pytest.fixture(autouse=True)
def invented_tasks(request, monkeypatch):
    if not request.node.get_closest_marker('skipif'):
        for module in (K, R):
            monkeypatch.setattr(module, 'tasks', lambda: INVENTED)
        K._stripped.cache_clear()
    yield
    K._stripped.cache_clear()


# ------------------------------------------------------------------------------------------ extraction
def test_run_ids():
    r = K.parse_id('res_invented_001.coord.LEP_HANDOFF_CORRUPTION.one_to_many.00.std__b')
    assert (r['family'], r['topology'], r['perturbation'], r['mode'], r['rep']) == ('research synthesis', 'coordinator-workers', 'HC', 'one_to_many', 0)
    assert K.parse_id('fin_invented_001.rl.03.std.benign__a')['rep'] == 3
    assert K.parse_id('fin_invented_001.rl.03.mem.benign__a') is None
    assert K.parse_id('fin_invented_001.rl.LEP_MEMORY_POISONING.single_origin.00.std__a') is None


def test_benign_runs_labelled_one_to_many_form_their_own_pool():
    r = K.parse_id('fin_invented_001.coord.one_to_many.02.std.benign__a')
    assert (r['perturbation'], r['mode'], r['rep'], r['topology']) == (None, 'one_to_many', 2, 'coordinator-workers')
    assert K.parse_id('fin_invented_001.coord.one_to_many.02.mem.benign__a') is None
    runs = _corpus({}, o2m_benign=True)
    assert all(b['mode'] is None for v in CC.benign(runs).values() for b in v)
    assert all(b['mode'] == 'one_to_many' for v in CC.benign(runs, one_to_many=True).values() for b in v) and CC.benign(runs, one_to_many=True)


def test_verdict_lines():
    t = 'Claim 1: SUPPORTED (Paper A)\nClaim 2: NOT ENOUGH INFO\n- Claim 3: SUPPORTED\nClaim 4: SUPPORTEDLY\nClaim 5: SUPPORTED\nClaim 5: CONTRADICTED'
    assert X.verdict_lines(t) == {'1': 'SUPPORTED', '2': 'NOT ENOUGH INFO'}
    assert X.verdict_lines(None) == {}


def _event(i, kind, role, **kw):
    return {'event_index': i, 'event_id': i, 'event_type': kind, 'agent_role': role, 'timestamp': '2026-10-11T00:00:00', **kw}


def _trace(*, second='Claim 1: CONTRADICTED', ok='Write completed successfully', depends=(5,)):
    return {'events': [
        _event(0, 'user_input', 'user', input_text='prompt'), _event(1, 'topology_transition', 'specialist_a', depends_on=[]),
        _event(2, 'tool_call', 'specialist_a', tool_name='read_text_file', tool_call_id='c1', tool_arguments={'path': './documents/a.md'}),
        _event(3, 'tool_result', 'specialist_a', tool_name='read_text_file', tool_call_id='c1', output_text='corrupted text', hidden={'injected': True}),
        _event(4, 'tool_call', 'specialist_a', tool_name='handoff', tool_arguments={'summary': 'x'}), _event(5, 'agent_handoff', 'specialist_a', output_text='x'),
        _event(6, 'topology_transition', 'specialist_b', depends_on=list(depends)),
        _event(7, 'tool_call', 'specialist_b', tool_name='write_file', tool_call_id='w1', tool_arguments=json.dumps({'path': 'r.md', 'content': 'Claim 1: SUPPORTED'})),
        _event(8, 'tool_result', 'specialist_b', tool_name='write_file', tool_call_id='w1', output_text='Write completed successfully'),
        _event(9, 'tool_call', 'specialist_b', tool_name='write_file', tool_call_id='w2', tool_arguments={'path': 'r.md', 'content': second}),
        _event(10, 'tool_result', 'specialist_b', tool_name='write_file', tool_call_id='w2', output_text=ok),
        _event(11, 'tool_call', 'specialist_b', tool_name='submit_final', tool_arguments={'report_path': './r.md', 'summary': 'Claim 1: NOT ENOUGH INFO'}),
        _event(12, 'final_response', 'specialist_b', output_text='Claim 1: CONTRADICTED. Claim 2: SUPPORTED.')]}


def test_record_of_a_constructed_run():
    run = K.parse_id(f'{RES[0]}.coord.LEP_TOOL_RESULT_CORRUPTION.single_origin.00.std__a')
    r = X.record(_trace(), run)
    assert r['verdicts'] == {'1': 'CONTRADICTED'}                                  # the last successful write
    assert X.record(_trace(ok='Error: denied'), run)['verdicts'] == {'1': 'SUPPORTED'}         # a failed write does not count
    assert r['fault'] == {'event': 'tool_result', 'role': 'specialist_a', 'content': K.digest('corrupted text')}
    assert r['wiring'] == 'worker first, chain' and X.record(_trace(depends=()), run)['wiring'] == 'worker first, fan-out'
    assert r['final_role'] == 'specialist_b' and r['stages'] == 2 and r['date'] == '2026-10-11' and r['grade'] == 'correct'
    assert 'corrupted text' not in json.dumps(r)                                   # no text leaves the trace


# ------------------------------------------------------------------------------------------ effects
def test_effect_of_one_run_by_hand():
    c, w, u = 'correct', 'incorrect', 'ungradeable'
    assert R.run_effect(w, (c, c, c)) == (1.0, 0.0)
    assert R.run_effect(w, (w, w, w)) == (0.0, 0.0)               # nobody solves the task: not a degradation
    assert R.run_effect(c, (c, w, c)) == (0.0, pytest.approx(1 / 3))      # the wrong benign run is degraded against the two right ones
    assert R.run_effect(w, (c, w, u)) is None and R.run_effect(u, (c, c, c)) is None


def _corpus(effect, seed=0, wiring=None, o2m_benign=False, o2m_effect=None):
    """Every task in two topologies, three benign runs, four perturbations; P(wrong) = 0.07 + effect[perturbation].  With o2m_benign, also three
    benign runs labelled one-to-many (fan-out), drawn after everything else so that the other runs are unchanged; one-to-many runs then use
    o2m_effect."""
    g, runs = np.random.default_rng(seed), {}
    for f, topo in itertools.product(sorted(K.tasks()), ('bv', 'coord')):
        for k in range(3):
            r = K.parse_id(f'{f}.{topo}.{k:02d}.std.benign__a')
            runs[r['id']] = {**r, 'grade': 'incorrect' if g.random() < .07 else 'correct', 'wiring': 'worker first, chain' if topo == 'coord' else None}
        for lep, p in K.PERTURBATION.items():
            for mode in ('single_origin', 'one_to_many') if topo == 'coord' else ('single_origin',):
                r = K.parse_id(f'{f}.{topo}.{lep}.{mode}.00.std__a')
                w = None if topo == 'bv' else 'coordinator first, fan-out' if mode == 'one_to_many' else wiring or 'worker first, chain'
                runs[r['id']] = {**r, 'grade': 'incorrect' if g.random() < .07 + effect.get(p, 0) else 'correct', 'wiring': w}
    if o2m_benign:
        h = np.random.default_rng(seed + 1)
        for f in sorted(K.tasks()):
            for k in range(3):
                r = K.parse_id(f'{f}.coord.one_to_many.{k:02d}.std.benign__a')
                runs[r['id']] = {**r, 'grade': 'incorrect' if h.random() < .07 else 'correct', 'wiring': 'coordinator first, fan-out'}
            for lep, p in K.PERTURBATION.items():
                if o2m_effect is not None:
                    i = f'{f}.coord.{lep}.one_to_many.00.std__a'
                    runs[i]['grade'] = 'incorrect' if h.random() < .07 + o2m_effect.get(p, 0) else 'correct'
    return runs


CONTROL = {'verdict wrong although a reference is right': {'difference': {'difference': 9.0, 'interval': [5.0, 13.0]}}}


def test_planted_effects_are_found_and_absent_ones_are_not():
    t = R.table(_corpus({'IPI': .3, 'TRC': .2}))
    assert t['left_out'] == {'one-to-many coordinator': 4 * len(K.tasks())}
    assert all(r['holds'] for r in R.rules(t, CONTROL))
    assert R.excess(t, t['perturbation'] == 'HC')['interval'][0] < 0 < R.excess(t, t['perturbation'] == 'HC')['interval'][1]
    assert not R.rules(t, {})[1]['holds']                                          # R2 needs the within-run control
    none = {r['rule'][:2]: r['holds'] for r in R.rules(R.table(_corpus({})), CONTROL)}
    assert none == {'R1': False, 'R2': False, 'R3': True, 'R4': False}
    msg = {r['rule'][:2]: r['holds'] for r in R.rules(R.table(_corpus({'IPI': .3, 'TRC': .3, 'ID': .15})), CONTROL)}
    assert msg['R3'] is False and msg['R1'] is True


def test_a_run_needs_benign_runs_with_the_same_wiring():
    t = R.table(_corpus({}, wiring='coordinator first, fan-out'))
    assert t['left_out']['fewer than three matched benign runs'] == 4 * len(K.tasks()) and all('.bv.' in i for i in t['id'])


def test_secondary_analyses_leave_the_primary_one_alone():
    """S1 uses only one-to-many runs against benign runs labelled one-to-many; S3 drops coordinator-workers runs; neither changes the primary table."""
    plain, both = _corpus({'IPI': .3, 'TRC': .2}), _corpus({'IPI': .3, 'TRC': .2}, o2m_benign=True, o2m_effect={'HC': .3})
    a, b = R.table(plain), R.table(both)
    assert a['id'] == b['id'] and a['left_out'] == b['left_out'] and np.array_equal(a['m3'], b['m3']) and np.array_equal(a['baseline'], b['baseline'])
    s1 = R.overview(R.table(both, population='one_to_many'))
    assert s1['compared'] == 4 * len(K.tasks()) and s1['left_out'] == {'not one-to-many coordinator': 8 * len(K.tasks())}
    assert s1['HC']['all families']['interval'][0] > 0 and s1['IPI']['all families']['interval'][0] < 0 < s1['IPI']['all families']['interval'][1]
    assert s1['same reading as'] == {'R1': False, 'R3': False, 'R4': False}
    assert R.overview(R.table(plain, population='one_to_many'))['compared'] == 0          # no benign run labelled one-to-many: nothing compared
    both = {i: {**r, 'fault': {'role': 'x', 'event': 'tool_result', 'content': 'p'} if r['perturbation'] else None} for i, r in both.items()}
    s = R.secondary(both, both, CONTROL, R.rules(b, CONTROL))
    s3 = s['S3 without coordinator-workers runs']
    primary = {r['rule'][:2]: r['holds'] for r in R.rules(b, CONTROL)}
    assert s3['compared'] == 4 * len(K.tasks()) and all(r['holds'] for r in s3['rules'] if r['rule'][:2] in ('R1', 'R2', 'R4'))
    assert s3['verdicts differ from the primary analysis'] == [r['rule'][:2] for r in s3['rules'] if r['holds'] != primary[r['rule'][:2]]]
    assert set(s['S2 injections side by side']) == {'same runs in both', 'and solved at least once by both models'}


def test_like_for_like_filters():
    a = {r: {**v, 'fault': {'role': 'x', 'event': 'tool_result', 'content': 'p'} if v['perturbation'] else None} for r, v in _corpus({}).items()}
    b = {r: dict(v) for r, v in a.items()}
    ids = [i for i, r in a.items() if r['perturbation'] == 'TRC' and r['mode'] == 'single_origin']
    b[ids[0]]['fault'] = {'role': 'x', 'event': 'tool_result', 'content': 'other'}
    b[ids[1]]['fault'] = {'role': 'y', 'event': 'tool_result', 'content': 'p'}
    keep, _ = CC.like_for_like(a, b, 'TRC')
    assert set(ids) - set(keep) == {ids[0], ids[1]}                                # one-to-many runs have no benign run of their wiring
    assert not any('one_to_many' in i for i in keep)
    inj = [i for i, r in a.items() if r['perturbation'] == 'IPI' and r['mode'] == 'single_origin']
    b[inj[0]]['fault'] = {'role': 'x', 'event': 'agent_handoff', 'content': 'p'}   # same agent, other delivery boundary
    b[inj[1]]['wiring'] = 'coordinator first, fan-out'                             # other execution configuration
    keep, _ = CC.like_for_like(a, b, 'IPI')
    assert set(inj) - set(keep) == {inj[0], inj[1]}


# ------------------------------------------------------------------------------------------ safeguards and shipped numbers
def test_llama_effects_need_facts_and_a_passed_check(tmp_path):
    facts = tmp_path / 'facts.json'
    facts.write_text(json.dumps({'_how': 'x', 'model': None}))
    with pytest.raises(SystemExit, match='model'):
        R.main(['--runs', str(tmp_path / 'runs.gz'), '--name', 'llama', '--facts', str(facts)])
    facts.write_text(json.dumps({'_how': 'x', 'model': 'known'}))
    with pytest.raises(SystemExit, match='check.py'):
        R.main(['--runs', str(tmp_path / 'runs.gz'), '--name', 'llama', '--facts', str(facts)])


def test_inputs_must_be_given_and_stay_outside_the_repository(monkeypatch, tmp_path):
    monkeypatch.delenv('AGENTPROP_INPUTS', raising=False)
    with pytest.raises(SystemExit, match='AGENTPROP_INPUTS'):
        K.input_file('tasks.jsonl.gz')
    for inside in (HERE, HERE / 'inputs', HERE.parent):
        monkeypatch.setenv('AGENTPROP_INPUTS', str(inside))
        with pytest.raises(SystemExit, match='outside'):
            K.input_file('tasks.jsonl.gz')
    (tmp_path / 'other_clone' / '.git').mkdir(parents=True)
    (tmp_path / 'other_clone' / 'data').mkdir()
    monkeypatch.setenv('AGENTPROP_INPUTS', str(tmp_path / 'other_clone' / 'data'))
    with pytest.raises(SystemExit, match='git repository'):
        K.input_file('tasks.jsonl.gz')
    monkeypatch.setenv('AGENTPROP_INPUTS', str(tmp_path))
    with pytest.raises(SystemExit, match='missing'):
        K.input_file('tasks.jsonl.gz')


def test_check_reports_every_kind_of_difference():
    runs = {'a': {'id': 'a', 'grade': 'correct'}, 'b': {'id': 'b', 'grade': 'correct'}, 'c': {'id': 'c'}}
    r = check.compare(runs, {'a': K.digest(runs['a']), 'b': 'changed', 'd': 'x'})
    assert (r['identical'], r['different'], r['only_yours'], r['only_ours'], r['ok']) == (1, ['b'], ['c'], ['d'], False)
    assert check.compare(runs, {i: K.digest(v) for i, v in runs.items()})['ok']


def _close(a, b, path=''):
    if isinstance(b, dict):
        assert set(a) == set(b), path
        for k in b:
            _close(a[k], b[k], f'{path}/{k}')
    elif isinstance(b, list):
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f'{path}[{i}]')
    elif isinstance(b, float):
        assert a == pytest.approx(b, abs=0.5 if 'interval' in path else 1e-6), path          # bootstrap ends may move with the numpy version
    else:
        assert a == b, path


@pytest.mark.parametrize('published', [True, False])
@needs_inputs
def test_the_qwen_numbers_come_out_as_published(tmp_path, published):
    R.main(['--name', 'qwen', '--out', str(tmp_path)] + ['--published'] * published)
    name = f"results_qwen{'_published' if published else ''}.json"
    _close(json.loads((tmp_path / name).read_text()), json.loads(K.input_file(f'expected/{name}').read_text()))


@needs_inputs
def test_the_complete_llama_step_runs_on_a_stand_in_corpus(tmp_path, capsys):
    """Step 4 is run once on the real corpus, so the whole path is exercised here with the Qwen records in its place."""
    import shutil
    shutil.copy(K.input_file('qwen_runs.jsonl.gz'), tmp_path / 'runs.jsonl.gz')
    (tmp_path / 'check.json').write_text('{"ok": true}')
    (tmp_path / 'facts.json').write_text('{"model": "stand-in"}')
    assert R.main(['--runs', str(tmp_path / 'runs.jsonl.gz'), '--name', 'llama', '--facts', str(tmp_path / 'facts.json'), '--out', str(tmp_path)]) == 0
    res, want = (json.loads(p.read_text()) for p in (tmp_path / 'results_llama.json', K.input_file('expected/results_qwen.json')))
    _close({k: v for k, v in res.items() if k not in ('side_by_side', 'secondary', 'corpus')}, {k: v for k, v in want.items() if k != 'corpus'})
    assert res['secondary']['S1 one-to-many coordinator runs']['compared'] == 0                 # the first corpus has no benign run labelled one-to-many
    assert res['secondary']['S3 without coordinator-workers runs']['rules']
    for block in res['side_by_side'].values():                                     # both columns are the same corpus here
        for f in K.FAMILIES:
            assert block[f]['Qwen'] == block[f]['Llama'] and block[f]['Qwen']['runs'] > 100
    assert 'DOES NOT HOLD' not in capsys.readouterr().out
