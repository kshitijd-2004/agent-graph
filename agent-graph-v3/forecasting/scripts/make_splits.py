"""Generate split manifests (never frozen by hand).

    python -m forecasting.scripts.make_splits [--config ...] [--profile P] [--set k=v ...]
        [--out-dir DIR] [--seeds 0 1 2] [--strata-table T.jsonl] [--feasibility-only]

Executions come from the trace INDEX alone (no trace file is read), so this is light.  One
manifest per (setting, held-out value, variant, seed), named
``<setting>[__<held_out>][__<variant>]__seed<k>.json``, holding the group -> split and uid -> split
assignment, dropped executions with reasons, counts, feasibility, and input provenance.

Campaign settings (``within_campaign``, ``heldout_campaign``) need each execution's campaign, which
the index does not carry: they read a STRATA TABLE (``splits.strata_table`` or ``--strata-table``;
JSONL rows ``{trace_id, campaign, campaign_window, campaign_month, harness, wiring}``) written by
``scripts/confound_audit.py --write-strata`` from the traces or from a dataset cache.
``splits.campaign_field`` selects which campaign definition the settings use (default
``campaign``; ``campaign_month`` / ``campaign_window`` are sensitivities).

Feasibility: every manifest records per-split counts of executions, groups and -- from the M2
calls ledger -- alarmed and negative PERTURBED executions (benign labels need the benign export and
are counted as unlabelled) against ``splits.feasibility.minima``.  For settings listed in
``splits.feasibility.enforce`` (default: the campaign settings) an infeasible manifest is not
written (``on_infeasible: refuse``, default; a ``<name>.infeasible.json`` report is written
instead) or written with ``feasibility.feasible = false`` (``on_infeasible: warn``).
``_feasibility_summary.json`` lists every manifest.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.core.schema import EvalMeta  # noqa: E402
from forecasting.data import config as C  # noqa: E402
from forecasting.data.index import load_index, make_uid, resolve  # noqa: E402
from forecasting.labels.ledgers import iter_jsonl, sha256_file  # noqa: E402
from forecasting.splits.assign import feasibility, integrity, make_split, manifest_bytes  # noqa: E402
from forecasting.splits.strata import CAMPAIGN_FIELDS  # noqa: E402

_ATTR = {'heldout_family': 'task_family', 'heldout_topology': 'topology', 'heldout_lep': 'lep',
         'heldout_campaign': 'campaign', 'within_campaign': 'campaign'}
CAMPAIGN_SETTINGS = ('within_campaign', 'heldout_campaign')
DEFAULT_ENFORCE = CAMPAIGN_SETTINGS


def load_strata(path) -> Dict[str, dict]:
    """trace_id -> strata row (campaign, campaign_window, campaign_month, harness, wiring)."""
    out: Dict[str, dict] = {}
    for r in iter_jsonl(path):
        out[str(r['trace_id'])] = r
    return out


def meta_from_index(r: dict, salt: str, strata: Optional[Mapping[str, dict]] = None,
                    campaign_field: str = 'campaign') -> EvalMeta:
    uid = make_uid(r['trace_id'], salt)
    leps = r.get('lep_codes') or []
    cond = 'benign' if (r.get('condition') == 'benign' or not leps) else 'perturbed'
    st = (strata or {}).get(r['trace_id']) or {}
    return EvalMeta(uid=uid, trace_id=r['trace_id'], fixture_id=r['fixture_id'], task_family=r.get('task_family'),
                    topology=r.get('topology'), condition=cond, lep=leps[0] if leps else None,
                    propagation_mode=r.get('propagation_mode'), repetition_index=r.get('repetition_index'),
                    campaign=st.get(campaign_field), campaign_month=st.get('campaign_month'),
                    wiring=st.get('wiring'), path=r.get('path'))


def label_status(cfg, metas) -> Optional[Dict[str, str]]:
    """uid -> 'alarm' | 'negative' for perturbed executions with a determinate frozen M2 call.
    Execution-level calls only (onset resolution and population selection are applied at load
    time, so instance-level counts can be slightly lower).  None when no calls ledger is configured."""
    p = C.get(cfg, 'labels.m2.calls_ledger')
    if not p or not Path(p).exists():
        return None
    uid_of = {m.trace_id: m.uid for m in metas if m.condition == 'perturbed'}
    out: Dict[str, str] = {}
    for r in iter_jsonl(p):
        u = uid_of.get(str(r.get('trace_id')))
        if u is not None and r.get('call') in ('positive', 'negative'):
            out[u] = 'alarm' if r['call'] == 'positive' else 'negative'
    return out


def manifest_name(setting: str, held_out, variant, seed: int) -> str:
    parts = [setting] + ([str(held_out)] if held_out else []) + ([variant] if variant else [])
    return '__'.join(parts) + f'__seed{seed}.json'


def generate(cfg, out_dir, seeds=None, strata_table=None, feasibility_only: bool = False, log=print) -> list:
    rows = load_index(C.get(cfg, 'corpus.index'))
    resolved, _ = resolve(rows, C.get(cfg, 'corpus.duplicate_trace_ids', 'last_wins'))
    salt = str(C.get(cfg, 'uid_salt'))
    sp = C.get(cfg, 'splits') or {}
    settings = sp.get('settings', [{'setting': 'in_distribution'}])
    needs_campaign = any(st['setting'] in CAMPAIGN_SETTINGS for st in settings)
    strata_path = C.resolve_path(strata_table or sp.get('strata_table'))   # relative -> repository root
    cfield = sp.get('campaign_field', 'campaign')
    if cfield not in CAMPAIGN_FIELDS:
        raise ValueError(f'splits.campaign_field must be one of {CAMPAIGN_FIELDS}, got {cfield!r}')
    strata = None
    skipped = []
    if strata_path:
        strata = load_strata(strata_path)
    elif needs_campaign:
        # no strata table: the campaign settings are SKIPPED (recorded in the summary), the others run
        skipped = [st for st in settings if st['setting'] in CAMPAIGN_SETTINGS]
        settings = [st for st in settings if st['setting'] not in CAMPAIGN_SETTINGS]
        log('[make_splits] WARNING: campaign settings skipped -- no strata table (splits.strata_table or '
            '--strata-table; write one with forecasting.scripts.confound_audit --write-strata)')
    metas = [meta_from_index(r, salt, strata, cfield) for _, r in sorted(resolved.items())]
    universe = sorted({m.fixture_id for m in metas})
    from forecasting.splits.clusters import related_document_clusters
    cl = related_document_clusters(universe)                 # for the integrity checks (benign / cluster)
    metas = [dataclasses.replace(m, cluster=cl[m.fixture_id]) for m in metas]
    meta_by_uid = {m.uid: m for m in metas}
    seeds = list(seeds if seeds is not None else sp.get('seeds', [0]))
    fz = sp.get('feasibility') or {}
    enforce = set(fz.get('enforce', DEFAULT_ENFORCE) or ())
    on_inf = fz.get('on_infeasible', 'refuse')
    if on_inf not in ('refuse', 'warn'):
        raise ValueError(f'splits.feasibility.on_infeasible must be refuse | warn, got {on_inf!r}')
    status = label_status(cfg, metas)
    prov = {'index': C.get(cfg, 'corpus.index'), 'index_sha256': sha256_file(C.get(cfg, 'corpus.index')),
            'corpus_name_recorded_only': C.get(cfg, 'corpus.name'), 'config': cfg.get('_config_path'),
            'profile': cfg.get('_profile'),
            'strata_table': str(strata_path) if strata_path else None,
            'strata_table_sha256': sha256_file(strata_path) if strata_path else None,
            'campaign_field': cfield if strata_path else None,
            'calls_ledger_for_feasibility': C.get(cfg, 'labels.m2.calls_ledger') if status is not None else None}
    if strata is not None:
        miss = sum(1 for m in metas if m.trace_id not in strata)
        prov['executions_without_strata_row'] = miss
        if miss:
            log(f'[make_splits] WARNING: {miss} executions have no strata row (campaign unknown)')
    out = Path(out_dir)
    from forecasting.splits.clusters import PRIMARY_GROUPING
    gkind = sp.get('grouping', PRIMARY_GROUPING)
    if gkind != PRIMARY_GROUPING:
        # manifest names do not encode the grouping: a non-primary grouping never overwrites the primary
        # manifests (audit 2026-12-13, splits F8; primary = cluster_ticker since 2026-12-14)
        out = out / f"grouping_{gkind}"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    summary = [{'setting': st['setting'], 'variant': st.get('variant'), 'skipped': 'no strata table'} for st in skipped]
    for st in settings:
        setting = st['setting']
        values = [None]
        if setting != 'in_distribution':
            ho = st.get('held_out', '*')
            attr = _ATTR[setting]
            values = sorted({getattr(m, attr) for m in metas if getattr(m, attr) is not None}) if ho == '*' else [ho]
        variant = st.get('variant', 'strict')
        for v in values:
            for seed in seeds:
                man = make_split(metas, setting, seed, held_out=v, variant=variant,
                                 grouping=gkind, fractions=sp.get('fractions', (0.6, 0.2, 0.2)),
                                 salt=sp.get('salt', 'agentprop-forecast-split-v1'), fixture_universe=universe,
                                 exclude_from_test=sp.get('exclude_from_test'))
                man['inputs'] = prov
                man['integrity'] = integrity(man, meta_by_uid)
                if not man['integrity']['ok']:
                    raise SystemExit(f"split integrity violated for {manifest_name(setting, v, man['variant'], seed)}: "
                                     f"{man['integrity']['violations'][:5]}")
                fe = feasibility(man, status, fz.get('minima'))
                fe['enforced'] = setting in enforce
                fe['label_source'] = ('frozen M2 calls ledger: perturbed executions only (benign labels need the '
                                      'benign export; counted as unlabelled)') if status is not None else None
                man['feasibility'] = fe
                name = manifest_name(setting, v, man['variant'], seed)
                p = out / name
                refused = fe['enforced'] and not fe['feasible'] and on_inf == 'refuse'
                summary.append({'manifest': name, 'feasible': fe['feasible'], 'enforced': fe['enforced'],
                                'written': not (refused or feasibility_only), 'problems': fe['problems'],
                                'per_split': fe['per_split'], 'cluster_disjoint': man['cluster_disjoint'],
                                'dropped_counts': man['dropped_counts'], 'scope': man.get('scope')})
                if not fe['feasible']:
                    log(f'[make_splits] {"REFUSED" if refused else "WARNING"} {name}: ' + '; '.join(fe['problems']))
                if feasibility_only:
                    continue
                rep = out / (name[:-len('.json')] + '.infeasible.json')
                if refused:
                    if p.exists():
                        p.unlink()                      # never leave a stale manifest behind
                    rep.write_text(json.dumps({k: man[k] for k in ('setting', 'held_out', 'variant', 'seed', 'counts',
                                                                    'dropped_counts', 'feasibility', 'inputs')
                                               if k in man} | ({'scope': man['scope']} if 'scope' in man else {}),
                                              sort_keys=True, indent=1))
                    continue
                if rep.exists():
                    rep.unlink()
                p.write_bytes(manifest_bytes(man))
                written.append(str(p))
    (out / '_feasibility_summary.json').write_text(json.dumps(summary, sort_keys=True, indent=1))
    if feasibility_only:
        log(json.dumps(summary, sort_keys=True, indent=1))
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description='generate split manifests')
    ap.add_argument('--config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--set', action='append', default=[], dest='overrides')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--seeds', type=int, nargs='*', default=None)
    ap.add_argument('--strata-table', default=None, help='overrides splits.strata_table')
    ap.add_argument('--feasibility-only', action='store_true',
                    help='print and write _feasibility_summary.json only; write no manifest')
    a = ap.parse_args(argv)
    cfg = C.load_config(a.config, a.profile, a.overrides)
    w = generate(cfg, a.out_dir or C.get(cfg, 'splits.out_dir'), a.seeds, a.strata_table, a.feasibility_only)
    print(json.dumps(w, indent=1))


if __name__ == '__main__':
    main()
