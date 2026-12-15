"""Audit manifest generator (scripts/audit_manifest.py): deterministic output, ``--check`` detects
changed / missing / added files, and the extracted content is internally consistent (key
references, leakage-audit test citations, official clone pins).  The real tree is only read; the
generator writes into temporary directories."""
import json
import shutil
from pathlib import Path

import pytest

from forecasting.scripts import audit_manifest as AM

ROOT = Path(__file__).resolve().parents[1]
DATE = '2026-12-02'


@pytest.fixture(scope='module')
def tree_copy(tmp_path_factory):
    dst = tmp_path_factory.mktemp('tree') / 'forecasting'
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache',
                                                              'AUDIT_MANIFEST.json', 'AUDIT_MANIFEST.md'))
    return dst


@pytest.fixture(scope='module')
def real_manifest():
    return AM.build_manifest(ROOT, DATE)


def test_deterministic_output(tree_copy, tmp_path):
    a = AM.build_manifest(tree_copy, DATE)
    b = AM.build_manifest(tree_copy, DATE)
    assert AM.dumps(a) == AM.dumps(b)
    assert AM.render_markdown(a) == AM.render_markdown(b)
    pa = AM.write(a, tmp_path / 'a')
    pb = AM.write(b, tmp_path / 'b')
    for x, y in zip(pa, pb):
        assert x.read_bytes() == y.read_bytes()
    # the only date in the output is the generation date
    assert json.loads(pa[0].read_text())['manifest']['generated'] == DATE
    c = AM.build_manifest(tree_copy, '2027-01-01')
    assert AM.dumps(c).replace('2027-01-01', DATE) == AM.dumps(a)


def test_inventory_covers_every_file(tree_copy):
    m = AM.build_manifest(tree_copy, DATE)
    listed = {f['path'] for f in m['files']['files']}
    on_disk = {p.relative_to(tree_copy).as_posix() for p in tree_copy.rglob('*') if p.is_file()}
    assert listed == on_disk                                     # the copy has no caches / outputs
    assert {f['role'] for f in m['files']['files']} <= {'source', 'test', 'config', 'doc', 'slurm', 'other'}
    assert 'scripts/audit_manifest.py' in listed and 'tests/test_audit_manifest.py' in listed
    assert all(len(f['sha256']) == 64 for f in m['files']['files'])


def test_check_detects_modified_missing_and_added_files(tree_copy, tmp_path):
    work = tmp_path / 'forecasting'
    shutil.copytree(tree_copy, work)
    pj, _ = AM.write(AM.build_manifest(work, DATE), work / 'docs')
    assert AM.check(work, pj) == {'changed': [], 'missing': [], 'added': []}
    assert AM.main(['--check', '--root', str(work)]) == 0
    with open(work / 'README.md', 'a') as f:
        f.write('\nmodified after the manifest was written\n')
    (work / 'synthetic.py').unlink()
    (work / 'docs' / 'NEW.md').write_text('# new\n')
    res = AM.check(work, pj)
    assert res == {'changed': ['README.md'], 'missing': ['synthetic.py'], 'added': ['docs/NEW.md']}
    assert AM.main(['--check', '--root', str(work)]) == 1


def test_key_references_and_citation_scan(real_manifest):
    key = real_manifest['references']['key_references']
    assert key['DyGFormer']['arxiv'] == '2303.13047' and key['DyGFormer']['arxiv_matches_references_md']
    assert key['TGN']['arxiv'] == '2006.10637' and key['TGN']['venue_consistent_with_references_md']
    assert 'GRL+' in key['TGN']['venue'] and 'not in the ICML 2020 main proceedings' in key['TGN']['venue']
    # every TGB-id occurrence is marked as TGB / a correction; no TGN venue claim lacks the workshop
    assert all(not s['status'].startswith('CHECK') for s in real_manifest['references']['citation_scan'])


def test_leakage_audit_cites_existing_tests(real_manifest):
    lk = real_manifest['leakage_tests']
    assert lk['channels'] and lk['by_keyword']
    assert lk['unresolved_references'] == []


def test_official_pins_match_clones(real_manifest):
    off = real_manifest['official_implementations']
    if not off['clones']:
        pytest.skip('official clones not available')
    by = {c['name']: c for c in off['clones']}
    for name in ('tgn', 'DyGLib'):
        assert by[name]['clean'] and by[name]['matches_references_md'], name
    assert off['code_pins'] and all(off['code_pins_found_in_clones'].values())


def test_decisions_and_registry_extracted(real_manifest):
    dec = {d['key']: d for d in real_manifest['approved_decisions']}
    assert dec['prophunter_is_tgn']['status'] == 'consistent'
    assert dec['baselines_retained']['status'] == 'consistent'
    assert dec['handoff_visibility']['status'] == 'consistent'
    assert set(real_manifest['registered_methods']) >= {'prophunter', 'dygformer', 'rgcn', 'position_control'}
    assert real_manifest['method_configs']['identical_n_trials'] is True


def test_every_approved_decision_is_reflected_in_the_tree(real_manifest):
    """D1-D6 and the 2026-12-03 requirements: every check passes against the audited tree."""
    dec = {d['key']: d for d in real_manifest['approved_decisions']}
    for k in ('D1_onset_boundary', 'D1_instance_end', 'D2_training_population', 'D3_selection_population',
              'D3_operational_threshold', 'D4_encoder_token_limit', 'D5_tgn_cell_dropped', 'D6_benign_selection', 'D6_partition_local_weights',
              'R1_lep_oracle_diagnostic', 'R2_within_lep_definition', 'R6_search_budget'):
        assert k in dec, k
    bad = {k: d['status'] for k, d in dec.items() if d['status'] not in ('consistent', 'evidence found')}
    assert not bad, bad
    mc = real_manifest['method_configs']
    assert mc['identical_n_trials_within_class'] == {'classical': True, 'neural': True}
    assert {k for k, v in mc['hpo_budgets'].items() if v['class'] == 'neural'} == {'prophunter', 'dygformer', 'rgcn', 'gru'}
