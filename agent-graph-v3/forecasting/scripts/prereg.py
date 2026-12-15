"""Write the hash-committed PRE-REGISTRATION record (approved N4, 2026-12-14; docs/PREREGISTRATION.md).

    python -m forecasting.scripts.prereg --profile final --split-manifest $SPLITS/in_distribution__seed0.json \
        --out $FC/prereg/final/PREREGISTRATION.json

Run AFTER the corpus / label freeze and the final rebuild (export, cache with evidence onsets, split manifests,
embeddings) and BEFORE any training of B8.  It records the identity of everything the confirmatory analysis depends
on, chooses the design-cell level of the primary endpoint from the PRIMARY VALIDATION split's label counts
(evaluation/endpoint.choose_level -- no score exists yet), and refuses to overwrite an existing record.
scripts/confirmatory.py --split test refuses to run unless the code, split-manifest and cache-manifest hashes still
equal the record's.  Commit the record (and docs/PREREGISTRATION.md) to git before training starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PKG = Path(__file__).resolve().parents[1]
CONFIRMATORY_METHODS = ('prophunter', 'structural', 'xgboost_content', 'gru', 'dygformer')
DIAGNOSTICS = ('telemetry_xgb', 'telemetry_xgb_notime', 'independent_cascade', 'independent_cascade_content',
               'independent_cascade_position', 'independent_cascade_content_position', 'xgboost', 'position_control',
               'position_control_trel')


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_record(cfg, profile: str, split_manifest: str, cache_dir: str) -> dict:
    from forecasting.data import config as C
    from forecasting.data.builder import cache_manifest, label_policy, load_cache, split_datasets
    from forecasting.evaluation import endpoint as EP
    from forecasting.scripts.train import code_hash, git_head, versions
    man = json.loads(Path(split_manifest).read_text())
    cm = cache_manifest(cache_dir)
    if not (cm.get('evidence_onsets') or {}).get('computed'):
        raise SystemExit('the cache has no evidence onsets: rebuild it with labels.m2.replay_package set')
    ev = C.get(cfg, 'evaluation') or {}
    ep = ev.get('endpoint') or {}
    recs = load_cache(cache_dir, [u for u, s in man['assignment'].items() if s == 'val'])
    ds = split_datasets(recs, man, 'm2', benign_export_available=cm.get('benign_export_available', False),
                        **label_policy(cfg))
    vds, vlab = ds['val']
    _, level_rec = EP.choose_level(vds, vlab, int(ep.get('k_max', EP.K_MAX)), ep.get('boundary', EP.DEFAULT_BOUNDARY),
                                   unit='split_group')
    configs = {p.name: sha_file(p) for p in sorted((PKG / 'configs').rglob('*.yaml'))}
    inputs = {k: (v or {}).get('sha256') for k, v in (cm.get('inputs') or {}).items()}
    return {
        'kind': 'agentprop-forecasting-preregistration', 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'profile': profile, 'corpus_name': C.get(cfg, 'corpus.name'),
        'split_manifest': split_manifest, 'split_manifest_sha256': sha_file(split_manifest),
        'split_salt': man.get('salt'), 'split_grouping': man.get('grouping'), 'split_seed': man.get('seed'),
        'cache_dir': cache_dir, 'cache_manifest_sha256': sha_file(Path(cache_dir) / 'manifest.json'),
        'label_inputs_sha256': inputs, 'evidence_onsets': cm.get('evidence_onsets'),
        'code_sha256': code_hash(), 'git_head': git_head(), 'config_sha256': configs,
        'endpoint': EP.ENDPOINT_ID, 'endpoint_level': level_rec['chosen'], 'endpoint_level_record': level_rec,
        'endpoint_support_thresholds': EP.SUPPORT, 'k_max': int(ep.get('k_max', EP.K_MAX)),
        'boundary': ep.get('boundary', EP.DEFAULT_BOUNDARY),
        'confirmatory_family': [f'prophunter - {b}' for b in CONFIRMATORY_METHODS[1:]], 'correction': 'Holm',
        'alpha_fwer': 0.05, 'diagnostics': list(DIAGNOSTICS), 'training_seeds': [0, 1, 2, 3, 4],
        'versions': versions(), 'python': platform.python_version(), 'analysis_plan': 'docs/PREREGISTRATION.md',
        'analysis_plan_sha256': sha_file(PKG / 'docs' / 'PREREGISTRATION.md'),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-config', default=None)
    ap.add_argument('--profile', required=True)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists: a pre-registration is never overwritten')
    from forecasting.data import config as C
    cfg = C.load_config(a.data_config, a.profile)
    rec = build_record(cfg, a.profile, a.split_manifest, a.cache_dir or C.get(cfg, 'cache.dir'))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: rec[k] for k in ('endpoint_level', 'split_manifest_sha256', 'cache_manifest_sha256',
                                          'code_sha256', 'git_head')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
