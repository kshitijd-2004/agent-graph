"""Implementation audit manifest for the AgentProp forecasting package.

    python -m forecasting.scripts.audit_manifest [--root forecasting] [--out-dir forecasting/docs]
        [--date YYYY-MM-DD] [--official-root DIR]
    python -m forecasting.scripts.audit_manifest --check [--root forecasting] [--manifest FILE]

Writes ``docs/AUDIT_MANIFEST.json`` and ``docs/AUDIT_MANIFEST.md``.  Everything is extracted at
generation time from the tree itself -- files and hashes, the documents (REFERENCES, FIDELITY,
BASELINES_*, PROPHUNTER_SPEC, LEAKAGE_AUDIT, EVALUATION, READINESS, every other doc's headings),
``configs/*.yaml``, module-level constants of the label / observation / feature / split modules,
an AST scan of the tests, the official clones' git state and the installed package metadata.
Nothing about those sources is hard-coded here except the list of AUTHOR DECISIONS relayed by the
lead on 2026-12-02 (``APPROVED_DECISIONS``), each of which is checked against the configuration.

Determinism: sorted keys, no timestamps except ``manifest.generated`` (``--date``, default today
UTC).  Two runs on an unchanged tree with the same ``--date`` give byte-identical outputs.

``--check`` recomputes the hash of every file listed in the manifest (no imports, no clone access)
and reports changed, missing and new files; the exit status is 1 if anything changed.

Run with the reference interpreter (/work/nvme/biha/kdhande_forecasting/venv/bin/python): package
versions are read from the running environment.  Login-node safe (seconds, no data access).
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import datetime as _dt
import hashlib
import importlib
import importlib.metadata as _md
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SCHEMA_VERSION = '1.0'
PKG = 'forecasting'
OUTPUTS = ('docs/AUDIT_MANIFEST.json', 'docs/AUDIT_MANIFEST.md')
EXCLUDED_DIRS = ('__pycache__', '.pytest_cache')
DEFAULT_OFFICIAL_ROOT = Path('/work/nvme/biha/kdhande_forecasting/official')

#: keywords that mark a test as a leakage / observation-boundary test (AST scan of tests/)
LEAKAGE_KEYWORDS = ('prefix', 'leak', 'privileged', 'invariance', 'uid', 'future', 'observe', 'isolation')

#: modules whose module-level UPPER_CASE constants are recorded (those defined in the module itself)
CONSTANT_MODULES = {
    'label_policies': ('labels.m2', 'labels.instances', 'labels.m3'),
    'feature_allowlists': ('core.observe', 'features.event_features', 'features.prefix_features',
                           'models.telemetry_xgb', 'models.position_control'),
    'splits': ('splits.assign', 'splits.clusters'),
}

#: method names (config ``method:``) of the neural class; equal search budgets are checked within each class
NEURAL_METHODS = ('prophunter', 'dygformer', 'rgcn', 'gru')

#: Author decisions relayed by the lead (2026-12-02 and 2026-12-03).  ``check`` = (kind, argument, expected).
APPROVED_DECISIONS: Tuple[Dict[str, Any], ...] = (
    {'key': 'prophunter_is_tgn', 'approved': '2026-12-02',
     'statement': 'PropHunter is the faithful TGN adaptation. Do not introduce a separate vanilla TGN competitor.',
     'check': ('registry_excludes', 'tgn', None)},
    {'key': 'baselines_retained', 'approved': '2026-12-02',
     'statement': 'Retain all six competing baselines and the position-only control.',
     'check': ('registry_includes', ['structural', 'telemetry_xgb', 'independent_cascade', 'xgboost', 'rgcn',
                                     'dygformer', 'position_control', 'prophunter'], None)},
    {'key': 'D1_onset_boundary', 'approved': '2026-12-02; confirmed as D1 2026-12-03',
     'statement': 'D1: checkpoint_issue is the primary forecasting cutoff: every prefix ends strictly before the '
                  "issuing event (the same agent's handoff / submit_final call) that exposes the alarming "
                  'checkpoint content (t < iss(l); docs/LABELS.md sec. 3.1). Older cutoffs only as sensitivities.',
     'check': ('config', 'policy.onset_boundary', 'checkpoint_issue')},
    {'key': 'D1_instance_end', 'approved': '2026-12-02; confirmed as D1 2026-12-03',
     'statement': "D1: every execution's prefixes end before the submit_final call that issues the first final "
                  'response (no prefix contains the final answer).',
     'check': ('config', 'policy.instance_end', 'final_issue')},
    {'key': 'D2_training_population', 'approved': '2026-12-03',
     'statement': 'D2: primary models train on all eligible benign and perturbed executions; perturbed-only '
                  'training is a configurable sensitivity (--train-condition perturbed).',
     'check': ('config', 'evaluation.train_condition', 'all')},
    {'key': 'D3_selection_population', 'approved': '2026-12-03',
     'statement': 'D3: early stopping, primary HPO selection and primary threshold calibration use perturbed-only '
                  'validation; the combined operational threshold is calibrated separately on its own '
                  '(combined) validation population.',
     'check': ('yaml_all', [('configs/data.yaml', 'evaluation.selection_population'),
                            ('configs/data.yaml', 'evaluation.fit_val_population')], None),
     'expected_values': {'evaluation.selection_population': 'perturbed', 'evaluation.fit_val_population': 'selection'}},
    {'key': 'D3_operational_threshold', 'approved': '2026-12-03',
     'statement': 'D3: the operational (combined) decision threshold is chosen on the combined validation '
                  'population, separately from the primary (perturbed-only) threshold.',
     'check': ('evidence', ['docs/EVALUATION.md'], r'(?i)operational[^\n]*threshold[^\n]*(combined|benign \+ perturbed)')},
    {'key': 'D4_encoder_token_limit', 'approved': '2026-12-03',
     'statement': 'D4: shared encoder token limit 8,192 for the embedding job and the content config used by '
                  'every content-aware method (one shared representation).',
     'check': ('yaml_all', [('configs/embed/qwen3_embedding_0.6b.yaml', 'overrides.max_tokens'),
                            ('configs/content/qwen3_cached.yaml', 'content.overrides.max_tokens')], 8192)},
    {'key': 'D5_tgn_cell_dropped', 'approved': '2026-12-03',
     'statement': 'D5: the disputed TGN cell aggregator=mean with message_function=mlp is excluded from the '
                  'PropHunter search (and refused by the model); the remaining TGN configurations are kept; no '
                  'separate vanilla TGN.',
     'check': ('yaml_contains', ('configs/prophunter.yaml', 'hpo.space.exclude'),
               {'aggregator': 'mean', 'message_function': 'mlp'})},
    {'key': 'D6_benign_selection', 'approved': '2026-12-03 (replaces single_template_hash, approved 2026-12-02)',
     'statement': 'D6: template_matched benign selection is primary (deterministic, label-independent, weights '
                  'from perturbed executions of the same related-document cluster in the same split partition: '
                  'no cross-split dependency); single_template_hash is a sensitivity.',
     'check': ('config', 'policy.benign_policy', 'template_matched')},
    {'key': 'D6_partition_local_weights', 'approved': '2026-12-03',
     'statement': 'D6 condition: matching weights are counted per related-document cluster within each split '
                  'partition (split_datasets passes per-partition counts), so no benign label depends on another '
                  'partition (tests/test_benign_matching.py).',
     'check': ('evidence', ['data/builder.py'], r'cluster_template_counts\(')},
    {'key': 'perturbed_only_primary', 'approved': '2026-12-02',
     'statement': 'Perturbed-only evaluation is primary; combined (pooled) evaluation is operational.',
     'check': ('evidence', ['docs/EVALUATION.md', 'docs/CONFOUNDS.md'], r'(?i)perturbed[- ]only|within[- ]perturbed')},
    {'key': 'complete_evidence_negatives_primary', 'approved': '2026-12-02',
     'statement': 'Complete-evidence negatives are primary.',
     'check': ('config', 'policy.population', 'primary')},
    {'key': 'unknowns_excluded', 'approved': '2026-12-02',
     'statement': 'Unknown M2 calls are excluded (never negatives).',
     'check': ('evidence', ['labels/m2.py', 'docs/LABELS.md'], r'(?i)unknown[^.\n]*exclu')},
    {'key': 'handoff_visibility', 'approved': '2026-12-02',
     'statement': 'Handoff visibility delivered_only applies to all executions.',
     'check': ('config', 'observation.handoff_sender_view', 'delivered_only')},
    {'key': 'R1_lep_oracle_diagnostic', 'approved': '2026-12-03',
     'statement': 'Requirement 1: the LEP training-alarm-rate score is a privileged oracle diagnostic control, not '
                  'a forecasting method; LEP identity is prohibited from every forecasting model.',
     'check': ('evidence', ['docs/EVALUATION.md', 'docs/CONFOUNDS.md'], r'(?i)oracle diagnostic')},
    {'key': 'R2_within_lep_definition', 'approved': '2026-12-03',
     'statement': 'Requirement 2: pooled perturbed-only performance is reported alongside within-LEP performance, '
                  'with the aggregation and weighting defined explicitly.',
     'check': ('evidence', ['docs/EVALUATION.md'], r'(?i)within[- ]LEP[^\n]*(weight|pair)')},
    {'key': 'R6_search_budget', 'approved': '2026-12-03',
     'statement': 'Requirement 6: equal modest search for every neural method (literature default first, seeded '
                  'draws), classical CPU methods with their own equal budget, five training seeds for final '
                  'comparisons.',
     'check': ('yaml_all', [('configs/prophunter.yaml', 'hpo.n_trials'), ('configs/dygformer.yaml', 'hpo.n_trials'),
                            ('configs/rgcn.yaml', 'hpo.n_trials'), ('configs/gru.yaml', 'hpo.n_trials')], 8)},
    {'key': 'dygformer_reference', 'approved': '2026-12-02',
     'statement': 'DyGFormer reference is arXiv:2303.13047 (NeurIPS 2023).',
     'check': ('reference', 'Towards Better Dynamic Graph Learning', '2303.13047')},
    {'key': 'tgn_venue', 'approved': '2026-12-02',
     'statement': 'TGN is arXiv:2006.10637, presented at the ICML 2020 Workshop on Graph Representation Learning '
                  'and Beyond (GRL+), not the ICML main conference.',
     'check': ('reference', 'Temporal Graph Networks for Deep Learning on Dynamic Graphs', '2006.10637')},
    # ---- author approval 2026-12-14 (DECISIONS_20261214.md as modified; docs/PREREGISTRATION.md)
    {'key': 'primary_baselines_20261214', 'approved': '2026-12-14',
     'statement': 'Primary baselines: structural (Katz/reachability), XGBoost, GRU, DyGFormer against PropHunter; '
                  'telemetry (+/- time), Independent Cascade, enhanced position control, design-cell oracle and '
                  'observable-LEP classifier are diagnostics; R-GCN optional; LLM monitor deferred.',
     'check': ('registry_includes', ['prophunter', 'structural', 'xgboost', 'gru', 'dygformer', 'telemetry_xgb',
                                     'independent_cascade', 'position_control'], None)},
    {'key': 'N1_N10_primary_endpoint_selection_20261214', 'approved': '2026-12-14',
     'statement': 'Primary endpoint: pair-weighted design-cell x handoff-landmark AUROC (k <= 4), evidence-free, five '
                  'seeds; hyperparameter selection and early stopping on the same statistic (validation only).',
     'check': ('yaml_all', [('configs/data.yaml', 'evaluation.endpoint.selection_metric'),
                            ('configs/data.yaml', 'evaluation.endpoint.boundary'),
                            ('configs/data.yaml', 'evaluation.endpoint.k_max')], None),
     'expected_values': {'evaluation.endpoint.selection_metric': 'endpoint', 'evaluation.endpoint.boundary':
                         'evidence_free', 'evaluation.endpoint.k_max': 4}},
    {'key': 'Dd_N4_splits_20261214', 'approved': '2026-12-14',
     'statement': 'Split grouping cluster_ticker (FinQA by company across years + two manual links), one new '
                  'deterministic salt, integrity checks, feasibility on train / validation labels only.',
     'check': ('yaml_all', [('configs/data.yaml', 'splits.grouping'), ('configs/data.yaml', 'splits.salt')], None),
     'expected_values': {'splits.grouping': 'cluster_ticker', 'splits.salt': 'agentprop-forecast-split-v2-20261214'}},
    {'key': 'De_J1_lr_range_20261214', 'approved': '2026-12-14',
     'statement': 'One learning-rate range [1e-4, 1e-2] for every neural method; trial 0 at the shared default.',
     'check': ('yaml_all', [('configs/prophunter.yaml', 'hpo.space.lr'), ('configs/dygformer.yaml', 'hpo.space.lr'),
                            ('configs/rgcn.yaml', 'hpo.space.lr'), ('configs/gru.yaml', 'hpo.space.lr')],
               {'log_uniform': [0.0001, 0.01]})},
)

KEY_REFERENCES = {
    'DyGFormer': {'title_contains': 'Towards Better Dynamic Graph Learning', 'arxiv': '2303.13047',
                  'venue': 'NeurIPS 2023 (main conference track), Advances in Neural Information Processing Systems 36'},
    'TGN': {'title_contains': 'Temporal Graph Networks for Deep Learning on Dynamic Graphs', 'arxiv': '2006.10637',
            'venue': 'arXiv preprint (2020); presented at the ICML 2020 Workshop on Graph Representation Learning '
                     'and Beyond (GRL+); not in the ICML 2020 main proceedings (PMLR v119)'},
}


# ======================================================================================= helpers
def _rel(p: Path, root: Path) -> str:
    return p.relative_to(root).as_posix()


def iter_files(root: Path) -> List[Path]:
    out = []
    for p in sorted(root.rglob('*')):
        if not p.is_file() or any(part in EXCLUDED_DIRS for part in p.relative_to(root).parts):
            continue
        if p.suffix == '.pyc' or _rel(p, root) in OUTPUTS:
            continue
        out.append(p)
    return out


def role_of(rel: str) -> str:
    if rel.startswith('tests/'):
        return 'test'
    if rel.startswith('slurm/'):
        return 'slurm'
    suf = Path(rel).suffix
    if suf == '.md':
        return 'doc'
    if suf in ('.yaml', '.yml', '.txt', '.json', '.toml', '.cfg', '.ini'):
        return 'config'
    if suf == '.py':
        return 'source'
    return 'other'


def file_record(p: Path, root: Path) -> Dict[str, Any]:
    data = p.read_bytes()
    lines = data.count(b'\n') + (1 if data and not data.endswith(b'\n') else 0)
    rel = _rel(p, root)
    return {'path': rel, 'role': role_of(rel), 'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data),
            'lines': lines}


def _git(args: Sequence[str], cwd: Path) -> Optional[str]:
    try:
        r = subprocess.run(['git', *args], cwd=str(cwd), capture_output=True, text=True, timeout=60)
    except Exception:  # pragma: no cover
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _read(root: Path, rel: str) -> str:
    p = root / rel
    return p.read_text(encoding='utf-8') if p.exists() else ''


def jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v if v == v and v not in (float('inf'), float('-inf')) else repr(v)
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((jsonable(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    raise TypeError(type(v).__name__)


# ---------------------------------------------------------------------------- markdown parsing
_FENCE = re.compile(r'^\s*(```|~~~)')
_HEAD = re.compile(r'^(#{1,6})\s+(.*?)\s*#*\s*$')
_SEP = re.compile(r'^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$')


def split_row(line: str) -> List[str]:
    """Cells of a markdown table row; '|' inside `code` or $math$ or escaped does not split."""
    s = line.strip()
    if s.startswith('|'):
        s = s[1:]
    if s.endswith('|') and not s.endswith('\\|'):
        s = s[:-1]
    cells, cur, code, math = [], [], False, False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == '\\' and i + 1 < len(s) and s[i + 1] == '|':
            cur.append('|')
            i += 2
            continue
        if ch == '`':
            code = not code
        elif ch == '$' and not code:
            math = not math
        if ch == '|' and not code and not math:
            cells.append(''.join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append(''.join(cur).strip())
    return cells


def md_parse(text: str) -> Dict[str, Any]:
    """Headings (with levels / line numbers), tables (with their heading path) and per-heading body
    lines of a markdown document; fenced code is skipped."""
    lines = text.splitlines()
    heads: List[Tuple[int, str]] = []
    headings, tables, bodies = [], [], {}
    fence = False
    i = 0
    cur_key = ''
    bodies[cur_key] = []
    while i < len(lines):
        ln = lines[i]
        if _FENCE.match(ln):
            fence = not fence
            i += 1
            continue
        if fence:
            i += 1
            continue
        m = _HEAD.match(ln)
        if m:
            level = len(m.group(1))
            heads = [h for h in heads if h[0] < level] + [(level, m.group(2))]
            headings.append({'level': level, 'title': m.group(2), 'line': i + 1})
            cur_key = ' > '.join(h[1] for h in heads)
            bodies.setdefault(cur_key, [])
            i += 1
            continue
        if ln.lstrip().startswith('|') and i + 1 < len(lines) and _SEP.match(lines[i + 1]):
            header = split_row(ln)
            start = i + 1
            rows = []
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith('|'):
                rows.append(split_row(lines[i]))
                i += 1
            tables.append({'section': cur_key, 'header': header, 'rows': rows, 'line': start})
            continue
        bodies[cur_key].append((i + 1, ln))
        i += 1
    return {'headings': headings, 'tables': tables, 'bodies': bodies}


def section_items(body: Sequence[Tuple[int, str]]) -> List[Dict[str, Any]]:
    """List items ('* ', '- ', '1. ') of a section body with their continuation lines joined."""
    items: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for no, ln in body:
        m = re.match(r'^(\s*)(?:[*-]|\d+\.)\s+(.*)$', ln)
        if m:
            cur = {'line': no, 'indent': len(m.group(1)), 'text': m.group(2).strip()}
            items.append(cur)
        elif cur is not None and ln.strip() and ln.startswith(' '):
            cur['text'] += ' ' + ln.strip()
        elif not ln.strip():
            cur = None
    return items


def find_section(parsed: Dict[str, Any], pattern: str) -> Tuple[str, List[Tuple[int, str]]]:
    rx = re.compile(pattern)
    for key, body in parsed['bodies'].items():
        if key and rx.search(key.split(' > ')[-1]):
            return key, body
    return '', []


def tables_under(parsed: Dict[str, Any], pattern: str) -> List[Dict[str, Any]]:
    rx = re.compile(pattern)
    return [t for t in parsed['tables'] if rx.search(t['section'])]


# ---------------------------------------------------------------------------- python sources
def module_level_names(path: Path) -> List[str]:
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
    except (SyntaxError, OSError):
        return []
    names = []
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for t in targets:
            if isinstance(t, ast.Name):
                names.append(t.id)
    return names


def module_constants(root: Path, modname: str) -> Dict[str, Any]:
    path = root / (modname.replace('.', '/') + '.py')
    names = [n for n in module_level_names(path) if n.isupper() and not n.startswith('_')]
    try:
        mod = importlib.import_module(f'{PKG}.{modname}')
    except Exception as exc:  # a module under concurrent edit must not break the manifest
        return {'_import_error': f'{type(exc).__name__}: {exc}'}
    out = {}
    for n in names:
        try:
            out[n] = jsonable(getattr(mod, n))
        except (TypeError, AttributeError):
            out[n] = f'<{type(getattr(mod, n, None)).__name__}>'
    return out


def raw_keys_read(path: Path) -> Dict[str, List[str]]:
    """String keys read from raw dictionaries in each top-level function of ``core/observe.py``
    (``x.get('k')`` and ``x['k']``)."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    out: Dict[str, List[str]] = {}
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        keys = set()
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get'
                    and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                keys.add(node.args[0].value)
            if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)):
                keys.add(node.slice.value)
        if keys:
            out[fn.name] = sorted(keys)
    return out


def registered_methods(root: Path) -> Dict[str, str]:
    """name -> file for every class decorated with ``@register`` that sets ``name = '...'``."""
    out = {}
    for p in sorted((root / 'models').glob('*.py')):
        try:
            tree = ast.parse(p.read_text(encoding='utf-8'))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            decos = {d.id if isinstance(d, ast.Name) else getattr(d, 'attr', '') for d in node.decorator_list}
            if 'register' not in decos:
                continue
            for st in node.body:
                if (isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'name' for t in st.targets)
                        and isinstance(st.value, ast.Constant)):
                    out[st.value.value] = _rel(p, root)
    return dict(sorted(out.items()))


def test_functions(root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """tests/<module>.py -> [{name, line, parametrized}] (AST; Test* class methods as Class::name)."""
    out = {}
    for p in sorted((root / 'tests').glob('test_*.py')):
        try:
            tree = ast.parse(p.read_text(encoding='utf-8'))
        except SyntaxError:
            out[p.stem] = []
            continue

        def info(fn, prefix=''):
            par = any('parametrize' in ast.unparse(d) for d in fn.decorator_list)
            return {'name': prefix + fn.name, 'line': fn.lineno, 'parametrized': par}
        fns = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test'):
                fns.append(info(node))
            elif isinstance(node, ast.ClassDef) and node.name.startswith('Test'):
                fns += [info(f, node.name + '::') for f in node.body
                        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and f.name.startswith('test')]
        out[p.stem] = fns
    return out


# ======================================================================================= sections
def section_files(root: Path) -> Dict[str, Any]:
    files = [file_record(p, root) for p in iter_files(root)]
    by_role: Dict[str, Dict[str, int]] = {}
    for f in files:
        r = by_role.setdefault(f['role'], {'files': 0, 'lines': 0, 'bytes': 0})
        r['files'] += 1
        r['lines'] += f['lines']
        r['bytes'] += f['size']
    tree = hashlib.sha256(''.join(f"{f['path']}\0{f['sha256']}\n" for f in files).encode()).hexdigest()
    return {'files': files, 'summary': {'by_role': by_role, 'n_files': len(files), 'tree_sha256': tree,
                                        'tree_sha256_definition': 'sha256 over "path\\0sha256\\n" of every listed file, '
                                                                  'in path order',
                                        'excluded': sorted(EXCLUDED_DIRS) + ['*.pyc'] + list(OUTPUTS)}}


def section_repository(root: Path) -> Dict[str, Any]:
    head = _git(['rev-parse', 'HEAD'], root)
    top = _git(['rev-parse', '--show-toplevel'], root)
    status = _git(['status', '--porcelain', '--', '.'], root) or ''
    tracked = _git(['ls-files', '--', '.'], root) or ''
    lines = [ln for ln in status.splitlines() if ln.strip()]
    untracked = all(ln.startswith('??') for ln in lines) and bool(lines) and not tracked
    return {'git_head': head, 'git_toplevel_name': Path(top).name if top else None,
            'package_dir': (Path(root).resolve().relative_to(Path(top).resolve()).as_posix() if top else None),
            'package_tracked_files': len(tracked.splitlines()) if tracked else 0,
            'package_untracked': untracked,
            'note': ('The forecasting package is NOT committed: it is untracked in the repository at the HEAD above. '
                     'The per-file sha256 values (and files.summary.tree_sha256) identify the audited state.'
                     if untracked else 'See package_tracked_files; uncommitted changes are identified by the per-file hashes.')}


def _ids(text: str) -> Dict[str, List[str]]:
    return {'arxiv': sorted(set(re.findall(r'(?<![\d.])(\d{4}\.\d{4,5})(?![\d])', text))),
            'doi': sorted(set(d.rstrip('.;,)') for d in re.findall(r'10\.\d{4,9}/[^\s;,()|]+', text)))}


def _status(text: str) -> str:
    for s in ('PARTIALLY VERIFIED', 'NOT VERIFIED', 'VERIFIED'):
        if s in text:
            return s
    return 'UNSTATED'


def section_references(root: Path) -> Dict[str, Any]:
    parsed = md_parse(_read(root, 'docs/REFERENCES.md'))
    papers, code, encoders = [], [], []
    for t in parsed['tables']:
        hdr = [h.lower() for h in t['header']]
        for row in t['rows']:
            if not row or not row[0]:
                continue
            rid = row[0]
            rec = dict(zip(hdr, row))
            if re.fullmatch(r'P\d+', rid):
                at = rec.get('authors; title', '')
                authors, _, title = at.partition(';')
                m = re.search(r'\*([^*]+)\*', title)
                papers.append({'id': rid, 'authors': authors.strip(), 'title': (m.group(1) if m else title).strip(),
                               'venue': rec.get('venue, year, volume/pages', ''),
                               'identifiers': rec.get('doi / arxiv', ''), **_ids(rec.get('doi / arxiv', '')),
                               'status': _status(row[-1]), 'status_text': row[-1]})
            elif re.fullmatch(r'C\d+', rid):
                code.append({'id': rid, **{k: v for k, v in rec.items() if k != 'id'}})
            elif re.fullmatch(r'E\d+', rid):
                encoders.append({'id': rid, 'item': rec.get('item', ''), 'revision': rec.get('pinned revision / version', ''),
                                 'license': rec.get('license', ''), 'status': _status(row[-1])})
    key = {}
    for name, spec in KEY_REFERENCES.items():
        row = next((p for p in papers if spec['title_contains'] in p['title']), None)
        venue_ok = None
        if row is not None and name == 'TGN':
            venue_ok = 'GRL+' in row['venue'] and bool(re.search(r'(?i)\bnot\b', row['venue']))
        elif row is not None:
            venue_ok = 'NeurIPS 2023' in row['venue']
        key[name] = {**spec, 'references_md_row': row['id'] if row else None,
                     'arxiv_matches_references_md': bool(row) and spec['arxiv'] in row['arxiv'],
                     'venue_consistent_with_references_md': venue_ok,
                     'references_md_status': row['status'] if row else None}
    # stale-citation scan: occurrences of the TGB id that are not explicitly marked as TGB / a correction
    stale = []
    tgb_id = '2307' + '.01026'                    # split so that this file does not match its own scan
    for p in iter_files(root):
        if p.suffix not in ('.py', '.md', '.yaml', '.yml', '.txt', '.sh', '.sbatch'):
            continue
        for no, ln in enumerate(p.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if tgb_id in ln:
                marked = bool(re.search(r'TGB|Temporal Graph Benchmark|brief|wrong', ln))
                stale.append({'file': _rel(p, root), 'line': no, 'finding': 'TGB arXiv id',
                              'status': 'marked as TGB / a correction' if marked else 'CHECK: not marked as TGB'})
            if re.search('ICML' + r' 2020', ln) and not re.search(r'(?i)workshop|GRL', ln):
                stale.append({'file': _rel(p, root), 'line': no, 'finding': 'TGN venue',
                              'status': 'CHECK: ICML 2020 without workshop / GRL+'})
    return {'source': 'docs/REFERENCES.md', 'papers': papers, 'official_code': code, 'content_encoders': encoders,
            'key_references': key, 'citation_scan': stale}


def _license(meta) -> str:
    expr = meta.get('License-Expression')
    if expr:
        return expr
    lic = (meta.get('License') or '').strip().splitlines()
    if len(lic) == 1 and len(lic[0]) <= 80:
        return lic[0]
    cls = [c.split('::')[-1].strip() for c in (meta.get_all('Classifier') or []) if c.startswith('License ::')]
    return '; '.join(cls) if cls else ('<full licence text in License field>' if lic else 'UNKNOWN')


def section_official(root: Path, official_root: Optional[Path]) -> Dict[str, Any]:
    refs = md_parse(_read(root, 'docs/REFERENCES.md'))
    expected = {}
    for t in refs['tables']:
        for row in t['rows']:
            for cell in row:
                m = re.search(r'official/([\w.-]+)`?\s*@\s*([0-9a-f]{40})', cell)
                if m:
                    expected[m.group(1)] = m.group(2)
    # pins asserted by the code itself
    code_pins = {}
    for rel in ('models/dygformer.py', 'tests/test_prophunter.py', 'tests/test_official_equivalence_prophunter.py'):
        p = root / rel
        if p.exists():
            for m in re.finditer(r"^([A-Z_]*REV[A-Z_]*)\s*=\s*'([0-9a-f]{40})'", p.read_text(encoding='utf-8'), re.M):
                code_pins[f'{rel}::{m.group(1)}'] = m.group(2)
    clones = []
    if official_root is not None and official_root.exists():
        for d in sorted(x for x in official_root.iterdir() if (x / '.git').exists()):
            head = _git(['rev-parse', 'HEAD'], d)
            dirty = _git(['status', '--porcelain'], d)
            lic = next((d / n for n in ('LICENSE', 'LICENSE.md', 'LICENSE.txt') if (d / n).exists()), None)
            first = ''
            if lic is not None:
                first = next((ln.strip() for ln in lic.read_text(errors='replace').splitlines() if ln.strip()), '')
            clones.append({'name': d.name, 'head': head, 'clean': dirty == '',
                           'shallow': _git(['rev-parse', '--is-shallow-repository'], d) == 'true',
                           'expected_by_references_md': expected.get(d.name),
                           'matches_references_md': expected.get(d.name) == head if d.name in expected else None,
                           'license_file': lic.name if lic else None,
                           'license_sha256': hashlib.sha256(lic.read_bytes()).hexdigest() if lic else None,
                           'license_first_line': first})
    pin_check = {k: any(c['head'] == v for c in clones) for k, v in code_pins.items()}
    # installed packages: every pinned requirement + the user-site deep-learning stack
    req = _read(root, 'env/requirements-forecasting.txt')
    pins = dict(re.findall(r'^([A-Za-z0-9_.\-]+)==([^\s#]+)', req, re.M))
    pkgs = []
    for name in sorted(set(pins) | {'torch', 'torch_geometric', 'numpy'}, key=str.lower):
        try:
            meta = _md.metadata(name)
            ver = meta['Version']
            lic = _license(meta)
        except _md.PackageNotFoundError:
            ver, lic = None, None
        pkgs.append({'name': name, 'installed': ver, 'pinned': pins.get(name),
                     'matches_pin': (ver == pins[name]) if name in pins and ver else None, 'license': lic})
    return {'official_root': str(official_root) if official_root else None, 'clones': clones,
            'code_pins': code_pins, 'code_pins_found_in_clones': pin_check,
            'python': platform.python_version(), 'machine': platform.machine(), 'packages': pkgs,
            'requirements_file': 'env/requirements-forecasting.txt',
            'notes': ['R-GCN official code (tkipf/relational-gcn, Keras/Theano; MichSchli/RelationPrediction, TF 1.4) '
                      'is not cloned or executed; R-GCN is verified against the paper formula (docs/REFERENCES.md C2-C4).',
                      'Clone HEADs are read with git at generation time; licences are the files in each clone.']}


_CATEGORY = (('preserved', 'preserved'), ('original tgn', 'preserved'), ('modified', 'modified'),
             ('replaced', 'modified'), ('adaptation', 'modified'), ('omitted', 'omitted'),
             ('added', 'new'), ('new', 'new'))


def _category(label: str) -> str:
    low = label.lower()
    for k, v in _CATEGORY:
        if k in low:
            return v
    return 'other'


def section_adaptations(root: Path) -> Dict[str, Any]:
    fid = md_parse(_read(root, 'docs/FIDELITY.md'))
    summary = []
    for t in fid['tables']:
        if [h.lower() for h in t['header']][:2] == ['method', 'source (verified)']:
            for row in t['rows']:
                summary.append(dict(zip([h.lower() for h in t['header']], row)))
    ledger: Dict[str, Dict[str, List[str]]] = {}
    for key, body in fid['bodies'].items():
        parts = key.split(' > ')
        if len(parts) < 2 or not re.search(r'(?i)component ledger', parts[-2] if len(parts) >= 2 else ''):
            continue
        method = parts[-1]
        for it in section_items(body):
            m = re.match(r'^([A-Z][\w -]+?):\s*(.*)$', it['text'])
            if not m:
                continue
            ledger.setdefault(method, {}).setdefault(_category(m.group(1)), []).append(
                f'{m.group(1)}: {m.group(2)}')
    tables = []
    for rel in ('docs/BASELINES_NEURAL.md', 'docs/BASELINES_CLASSICAL.md', 'docs/PROPHUNTER_SPEC.md'):
        for t in md_parse(_read(root, rel))['tables']:
            hdr = [h.lower() for h in t['header']]
            if hdr[:2] in (['component', 'status'], ['component', 'kind']):
                rows = [{'component': r[0], 'status': r[1] if len(r) > 1 else '',
                         'notes': r[2] if len(r) > 2 else '',
                         'category': _category(r[1] if len(r) > 1 else '') if hdr[1] == 'status' else
                         {'TGN': 'preserved', 'HET': 'modified', 'FORECAST': 'modified', 'HET/FORECAST': 'modified',
                          'NEW': 'new'}.get((r[1] if len(r) > 1 else '').strip(), 'other')} for r in t['rows']]
                tables.append({'document': rel, 'section': t['section'], 'line': t['line'], 'rows': rows})
    return {'fidelity_summary': summary, 'component_ledger': ledger, 'component_tables': tables,
            'sources': ['docs/FIDELITY.md', 'docs/BASELINES_NEURAL.md', 'docs/BASELINES_CLASSICAL.md',
                        'docs/PROPHUNTER_SPEC.md']}


def _yaml(path: Path) -> Any:
    import yaml
    return yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else None


def _block_comments(text: str, block: str) -> Dict[str, str]:
    """Comment lines immediately above each key of a top-level YAML block (and inline comments)."""
    out, inblock, pending = {}, False, []
    for ln in text.splitlines():
        if re.match(rf'^{block}:\s*(#.*)?$', ln):
            inblock, pending = True, []
            continue
        if inblock and re.match(r'^\S', ln) and not ln.startswith('#'):
            break
        if not inblock:
            continue
        s = ln.strip()
        if s.startswith('#'):
            pending.append(s.lstrip('#').strip())
            continue
        m = re.match(r'^\s{2}([\w.]+):\s*([^#]*?)\s*(?:#\s*(.*))?$', ln)
        if m:
            txt = ' '.join(pending + ([m.group(3)] if m.group(3) else []))
            out[m.group(1)] = txt
            pending = []
    return out


def _get(d: Any, dotted: str) -> Any:
    for k in dotted.split('.'):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def section_label_policies(root: Path) -> Dict[str, Any]:
    cfg = _yaml(root / 'configs/data.yaml') or {}
    text = _read(root, 'configs/data.yaml')
    profiles = {}
    for name, ov in (cfg.get('profiles') or {}).items():
        sel = {k: v for k, v in (ov or {}).items() if k.split('.')[0] in ('policy', 'observation', 'labels')}
        if sel:
            profiles[name] = jsonable(sel)
    return {'config': 'configs/data.yaml', 'policy': jsonable(cfg.get('policy')),
            'policy_comments': _block_comments(text, 'policy'), 'observation': jsonable(cfg.get('observation')),
            'label_sources': jsonable(cfg.get('labels')), 'sensitivity_profiles': profiles,
            'module_constants': {m: module_constants(root, m) for m in CONSTANT_MODULES['label_policies']},
            'documentation': 'docs/LABELS.md'}


def section_features(root: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {'module_constants': {m: module_constants(root, m) for m in CONSTANT_MODULES['feature_allowlists']}}
    try:
        schema = importlib.import_module(f'{PKG}.core.schema')
        out['observed_event_fields'] = [f.name for f in dataclasses.fields(schema.ObservedEvent)]
        out['observed_execution_fields'] = [f.name for f in dataclasses.fields(schema.ObservedExecution)]
        out['eval_meta_fields_reporting_only'] = [f.name for f in dataclasses.fields(schema.EvalMeta)]
    except Exception as exc:  # pragma: no cover
        out['schema_error'] = f'{type(exc).__name__}: {exc}'
    keys = raw_keys_read(root / 'core/observe.py')
    groups = {}
    for name, rel in registered_methods(root).items():
        try:
            mod = importlib.import_module(f"{PKG}.{rel[:-3].replace('/', '.')}")
        except Exception as exc:  # pragma: no cover
            groups[name] = {'_import_error': f'{type(exc).__name__}: {exc}'}
            continue
        cls = next((c for c in vars(mod).values() if isinstance(c, type) and getattr(c, 'name', None) == name), None)
        attrs = {a: jsonable(getattr(cls, a)) for a in ('allowed_groups', 'default_groups') if hasattr(cls, a)}
        if attrs:
            groups[name] = attrs
    out['method_feature_groups'] = groups
    docs = {}
    for rel in ('models/telemetry_xgb.py', 'models/position_control.py', 'features/event_features.py'):
        try:
            docs[rel] = ast.get_docstring(ast.parse(_read(root, rel))) or ''
        except SyntaxError:
            docs[rel] = ''
    out['feature_definitions_docstrings'] = docs
    out['raw_keys_read_by_function'] = keys
    out['raw_keys_model_path'] = sorted({k for f, ks in keys.items() if not f.startswith('eval_meta') for k in ks})
    out['raw_keys_eval_meta_only'] = sorted({k for f, ks in keys.items() if f.startswith('eval_meta') for k in ks}
                                            - set(out['raw_keys_model_path']))
    out['notes'] = ('raw_keys_* are string keys read with .get(...) / [...] in core/observe.py, per top-level function '
                    '(AST); they include keys of nested dicts (tool arguments, observable, metadata context). '
                    'eval_meta builds EvalMeta, which models never receive.')
    return out


def section_splits(root: Path) -> Dict[str, Any]:
    cfg = _yaml(root / 'configs/data.yaml') or {}
    doc = ''
    try:
        doc = ast.get_docstring(ast.parse(_read(root, 'splits/assign.py'))) or ''
    except SyntaxError:
        pass
    return {'config': jsonable(cfg.get('splits')), 'module_constants':
            {m: module_constants(root, m) for m in CONSTANT_MODULES['splits']},
            'rules': doc, 'documentation': 'docs/SPLITS.md',
            'headings': [h['title'] for h in md_parse(_read(root, 'docs/SPLITS.md'))['headings']]}


def section_method_configs(root: Path) -> Dict[str, Any]:
    methods, ablations = {}, {}
    for p in sorted((root / 'configs').glob('*.yaml')):
        if p.name == 'data.yaml':
            continue
        c = _yaml(p) or {}
        hpo = c.get('hpo') or {}
        methods[p.stem] = {'method': c.get('method'), 'model': jsonable(c.get('model')),
                           'trainer': jsonable(c.get('trainer')),
                           'hpo': {k: jsonable(v) for k, v in hpo.items() if k != 'space'},
                           'hpo_space_keys': sorted(k for k in (hpo.get('space') or {}) if k not in ('default', 'exclude')),
                           'hpo_space_exclusions': jsonable((hpo.get('space') or {}).get('exclude') or []),
                           'ablations': sorted(c.get('ablations') or {})}
    for p in sorted((root / 'configs').glob('*/*.yaml')):
        ablations[_rel(p, root)] = jsonable(_yaml(p))
    budgets = {k: (v['hpo'].get('n_trials'), v['hpo'].get('max_epochs')) for k, v in methods.items() if v['hpo']}
    # Search protocol (requirement 6, 2026-12-03): equal budget WITHIN each method class -- every
    # neural method gets the same trials (literature default + seeded draws); classical CPU methods
    # share their own budget.  Equality is checked per class, not across classes.
    cls = {k: ('neural' if methods[k]['method'] in NEURAL_METHODS else 'classical') for k in budgets}
    by_cls: Dict[str, Dict[str, Any]] = {}
    for k, (a, b) in budgets.items():
        by_cls.setdefault(cls[k], {})[k] = a
    identical = {c: len(set(v.values())) == 1 for c, v in sorted(by_cls.items())}
    return {'methods': methods, 'other_configs': ablations,
            'hpo_budgets': {k: {'n_trials': a, 'max_epochs': b, 'class': cls[k]} for k, (a, b) in budgets.items()},
            'n_trials_by_class': {c: sorted(set(v.values())) for c, v in sorted(by_cls.items())},
            'identical_n_trials_within_class': identical,
            'identical_n_trials': all(identical.values()) if budgets else None}


def _test_refs(cell: str, last_mod: Optional[str]) -> Tuple[List[Tuple[str, Optional[str]]], Optional[str]]:
    out = []
    for m in re.finditer(r'(?P<mod>test_\w+)?::(?P<fn>test_\w+)|(?P<solo>\btest_\w+\b)', cell):
        if m.group('fn'):
            mod = m.group('mod') or last_mod
            out.append((mod, m.group('fn')))
            last_mod = mod
        else:
            out.append((m.group('solo'), None))
            last_mod = m.group('solo')
    return out, last_mod


def section_leakage(root: Path) -> Dict[str, Any]:
    tests = test_functions(root)
    names = {mod: {t['name'] for t in fns} for mod, fns in tests.items()}
    parsed = md_parse(_read(root, 'docs/LEAKAGE_AUDIT.md'))
    channels, unresolved = [], []
    for t in tables_under(parsed, r'(?i)graph- and model-level|model-level channels'):
        hdr = [h.lower() for h in t['header']]
        ti = next((i for i, h in enumerate(hdr) if h.startswith('test')), len(hdr) - 1)
        for row in t['rows']:
            refs, last = [], None
            for part in re.split(r';', row[ti] if ti < len(row) else ''):
                r, last = _test_refs(part, last)
                refs += r
            res = []
            for mod, fn in refs:
                if fn is None:
                    ok = mod in names
                    ref = f'tests/{mod}.py'
                else:
                    ok = mod in names and fn in names[mod]
                    ref = f'tests/{mod}.py::{fn}'
                res.append({'ref': ref, 'exists': ok})
                if not ok:
                    unresolved.append(ref)
            channels.append({'channel': row[0], 'mechanism': row[1] if len(row) > 1 else '',
                             'prevention': row[2] if len(row) > 2 else '', 'tests': res})
    prohibited = []
    for t in tables_under(parsed, r'(?i)prohibited inputs'):
        for row in t['rows']:
            prohibited.append(dict(zip([h.lower() for h in t['header']], row)))
    by_kw = []
    referenced = {c['ref'] for ch in channels for c in ch['tests']}
    for mod, fns in tests.items():
        for f in fns:
            kws = [k for k in LEAKAGE_KEYWORDS if k in f['name'].lower()]
            if kws:
                ref = f'tests/{mod}.py::{f["name"]}'
                by_kw.append({'ref': ref, 'keywords': kws, 'parametrized': f['parametrized'],
                              'channels': sorted(ch['channel'] for ch in channels
                                                 if any(c['ref'] == ref for c in ch['tests'])),
                              'module_cited_by_channels': sorted(ch['channel'] for ch in channels
                                                                 if any(c['ref'] == f'tests/{mod}.py' for c in ch['tests'])),
                              'listed_in_leakage_audit': ref in referenced})
    n_tests = sum(len(v) for v in tests.values())
    return {'keywords': list(LEAKAGE_KEYWORDS), 'by_keyword': by_kw, 'channels': channels,
            'prohibited_inputs': prohibited, 'unresolved_references': sorted(set(unresolved)),
            'test_inventory': {'modules': {m: len(v) for m, v in tests.items()}, 'n_test_functions': n_tests,
                               'note': 'AST count of test functions (parametrized cases count once); '
                                       'run pytest --collect-only for collected test items.'},
            'source': 'docs/LEAKAGE_AUDIT.md section 4 + AST scan of tests/'}


def section_evaluation(root: Path) -> Dict[str, Any]:
    parsed = md_parse(_read(root, 'docs/EVALUATION.md'))
    sections = []
    for h in parsed['headings']:
        if h['level'] < 2:
            continue
        key = next(k for k in parsed['bodies'] if k.split(' > ')[-1] == h['title'])
        items = []
        for it in section_items(parsed['bodies'][key]):
            m = re.match(r'^\*\*([^*]+)\*\*\s*(.*)$', it['text'])
            if m:
                items.append({'term': m.group(1).strip(), 'definition': m.group(2).lstrip(':=,—- ').strip(),
                              'line': it['line']})
        defs = []
        for t in parsed['tables']:
            if t['section'] == key and len(t['header']) >= 2:
                defs += [{'term': r[0], 'definition': r[1], 'line': t['line']} for r in t['rows'] if len(r) >= 2]
        paras, cur = [], []
        for _, ln in parsed['bodies'][key]:
            if not ln.strip() or re.match(r'^\s*(?:[*-]|\d+\.)\s', ln) or ln.startswith((' ', '|')):
                if cur:
                    paras.append(' '.join(cur))
                cur = []
                continue
            cur.append(ln.strip())
        if cur:
            paras.append(' '.join(cur))
        sections.append({'heading': h['title'], 'line': h['line'], 'definitions': items + defs, 'text': paras})
    return {'source': 'docs/EVALUATION.md', 'sections': sections, 'evaluation_config':
            jsonable((_yaml(root / 'configs/data.yaml') or {}).get('evaluation'))}


def section_readiness(root: Path) -> Dict[str, Any]:
    parsed = md_parse(_read(root, 'docs/READINESS.md'))
    _, body = find_section(parsed, r'(?i)untested')
    untested = [{'line': it['line'], 'text': it['text']} for it in section_items(body) if it['indent'] == 0]
    decisions = []
    # the open-decision tables of READINESS sec. 3 only (pilot decisions, deferred decisions, judgement calls);
    # sec. 1 ("Approved decisions ...") describes implemented decisions and is not parsed here
    for t in tables_under(parsed, r'(?i)unresolved|needed before|deferred until|judgement calls'):
        hdr = [h.lower() or 'id' for h in t['header']]
        decisions += [dict(zip(hdr, r)) for r in t['rows']]
    return {'source': 'docs/READINESS.md', 'implemented_but_untested': untested, 'open_author_decisions': decisions}


def section_documents(root: Path) -> List[Dict[str, Any]]:
    out = []
    for p in sorted((root / 'docs').glob('*.md')) + [root / 'README.md', root / 'slurm/README.md',
                                                     root / 'env/ENVIRONMENT.md']:
        rel = _rel(p, root)
        if not p.exists() or rel in OUTPUTS:
            continue
        hs = md_parse(p.read_text(encoding='utf-8'))['headings']
        out.append({'path': rel, 'title': hs[0]['title'] if hs else '',
                    'sections': [h['title'] for h in hs if h['level'] == 2]})
    return out


def section_decisions(root: Path, refs: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = _yaml(root / 'configs/data.yaml') or {}
    reg = registered_methods(root)
    out = []
    for d in APPROVED_DECISIONS:
        kind, arg, exp = d['check']
        rec = {'key': d['key'], 'statement': d['statement'],
               'source': f"author decision relayed by the lead, approved {d.get('approved', '2026-12-02')}"}
        if kind == 'config':
            val = _get(cfg, arg)
            rec.update(check=f'configs/data.yaml {arg} == {exp!r}', configured=val,
                       status='consistent' if val == exp else 'DIFFERS')
            if val != exp:
                rec['configured_comment'] = _block_comments(_read(root, 'configs/data.yaml'), arg.split('.')[0]).get(
                    arg.split('.', 1)[1], '')
        elif kind == 'yaml_all':
            per = d.get('expected_values') or {}
            want = {f'{f}:{k}': per.get(k, exp) for f, k in arg}
            vals = {f'{f}:{k}': _get(_yaml(root / f) or {}, k) for f, k in arg}
            rec.update(check=' and '.join(f'{fk} == {want[fk]!r}' for fk in vals), configured=vals,
                       status='consistent' if all(vals[fk] == want[fk] for fk in vals) else 'DIFFERS')
        elif kind == 'yaml_contains':
            f, k = arg
            val = _get(_yaml(root / f) or {}, k)
            rec.update(check=f'{f} {k} contains {exp!r}', configured=jsonable(val),
                       status='consistent' if isinstance(val, list) and exp in val else 'DIFFERS')
        elif kind == 'registry_excludes':
            rec.update(check=f'no registered method named {arg!r}', configured=sorted(reg),
                       status='consistent' if arg not in reg else 'DIFFERS')
        elif kind == 'registry_includes':
            missing = [x for x in arg if x not in reg]
            rec.update(check='registered methods include ' + ', '.join(arg), configured=reg,
                       status='consistent' if not missing else f'DIFFERS (missing {missing})')
        elif kind == 'reference':
            row = next((p for p in refs['papers'] if arg in p['title']), None)
            ok = bool(row) and exp in row['arxiv']
            rec.update(check=f'docs/REFERENCES.md row with arXiv {exp}', configured=row['id'] if row else None,
                       status='consistent' if ok else 'DIFFERS')
        elif kind == 'evidence':
            hits = []
            for rel in arg:
                for no, ln in enumerate(_read(root, rel).splitlines(), 1):
                    if re.search(exp, ln):
                        hits.append(f'{rel}:{no}: {ln.strip()[:160]}')
            rec.update(check=f'lines matching {exp!r} in ' + ', '.join(arg), evidence=hits,
                       status='evidence found' if hits else 'NO EVIDENCE FOUND')
        out.append(rec)
    return out


def build_manifest(root: Path, date: str, official_root: Optional[Path] = DEFAULT_OFFICIAL_ROOT) -> Dict[str, Any]:
    root = Path(root).resolve()
    refs = section_references(root)
    return {
        'manifest': {'schema_version': SCHEMA_VERSION, 'generated': date,
                     'generator': 'forecasting/scripts/audit_manifest.py',
                     'command': 'python -m forecasting.scripts.audit_manifest',
                     'scope': 'implementation and lightweight verification only; no model trained, no results exist'},
        'repository': section_repository(root),
        'files': section_files(root),
        'documents': section_documents(root),
        'approved_decisions': section_decisions(root, refs),
        'references': refs,
        'official_implementations': section_official(root, official_root),
        'architectural_adaptations': section_adaptations(root),
        'registered_methods': registered_methods(root),
        'label_policies': section_label_policies(root),
        'feature_allowlists': section_features(root),
        'splits': section_splits(root),
        'method_configs': section_method_configs(root),
        'leakage_tests': section_leakage(root),
        'evaluation_definitions': section_evaluation(root),
        'remaining_untested': section_readiness(root),
    }


# ======================================================================================= markdown
def _esc(s: Any) -> str:
    return str(s).replace('|', '\\|').replace('\n', ' ')


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> List[str]:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(_esc(c) for c in r) + ' |' for r in rows]
    return out + ['']


def _kv(d: Any) -> str:
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def render_markdown(m: Dict[str, Any]) -> str:
    L: List[str] = []
    mf, repo, files = m['manifest'], m['repository'], m['files']
    L += ['# Implementation audit manifest — AgentProp forecasting', '',
          f"Generated {mf['generated']} by `{mf['generator']}` (`{mf['command']}`). Machine-readable version: "
          '`docs/AUDIT_MANIFEST.json` (same content). Every entry below is extracted from the tree at generation '
          'time; re-run the generator after any change, and `--check` to detect changed files.', '',
          f"**Scope.** {mf['scope']}.", '',
          '## 1. Repository state', '',
          f"* git HEAD: `{repo['git_head']}` (repository `{repo['git_toplevel_name']}`, package `{repo['package_dir']}`)",
          f"* {repo['note']}",
          f"* files: {files['summary']['n_files']}; tree sha256 `{files['summary']['tree_sha256']}` "
          f"({files['summary']['tree_sha256_definition']})", '']
    L += _table(['role', 'files', 'lines', 'bytes'],
                [(r, v['files'], v['lines'], v['bytes']) for r, v in sorted(files['summary']['by_role'].items())])
    L += ['## 2. Approved author decisions and their configured state', '']
    L += _table(['key', 'decision', 'source', 'check', 'configured', 'status'],
                [(d['key'], d['statement'], d.get('source', ''), d['check'],
                  _kv(d.get('configured')) if 'configured' in d else '; '.join(d.get('evidence', [])[:3]),
                  d['status'] + (f" — config comment: {d['configured_comment']}" if d.get('configured_comment') else ''))
                 for d in m['approved_decisions']])
    refs = m['references']
    L += ['## 3. Publication references (from `docs/REFERENCES.md`)', '', '**Key references.**', '']
    L += _table(['method', 'arXiv', 'venue', 'REFERENCES.md row', 'arXiv matches', 'venue consistent', 'status'],
                [(k, v['arxiv'], v['venue'], v['references_md_row'], v['arxiv_matches_references_md'],
                  v['venue_consistent_with_references_md'], v['references_md_status'])
                 for k, v in sorted(refs['key_references'].items())])
    L += _table(['id', 'authors', 'title', 'venue', 'arXiv', 'DOI', 'status'],
                [(p['id'], p['authors'], p['title'], p['venue'], ', '.join(p['arxiv']), ', '.join(p['doi']), p['status'])
                 for p in refs['papers']])
    L += ['Citation scan of the package (every occurrence of the TGB arXiv id, and "ICML 2020" without a workshop '
          'mention):', '']
    L += (_table(['file', 'line', 'finding', 'status'], [(s['file'], s['line'], s['finding'], s['status'])
                                                         for s in refs['citation_scan']])
          if refs['citation_scan'] else ['none', ''])
    off = m['official_implementations']
    L += ['## 4. Official implementations and pinned software', '']
    L += _table(['clone', 'HEAD', 'clean', 'shallow', 'expected (REFERENCES.md)', 'match', 'licence file', 'licence (first line)'],
                [(c['name'], c['head'], c['clean'], c['shallow'], c['expected_by_references_md'],
                  c['matches_references_md'], c['license_file'], c['license_first_line']) for c in off['clones']])
    L += ['Pins asserted in code: ' + ', '.join(f'`{k}` = `{v}` (in a clone: {off["code_pins_found_in_clones"][k]})'
                                                 for k, v in sorted(off['code_pins'].items())), '',
          f"Python {off['python']} ({off['machine']}).", '']
    L += _table(['package', 'installed', 'pinned', 'matches', 'licence'],
                [(p['name'], p['installed'], p['pinned'], p['matches_pin'], p['license']) for p in off['packages']])
    L += [f'* {n}' for n in off['notes']] + ['']
    ad = m['architectural_adaptations']
    L += ['## 5. Architectural adaptations', '', 'Per-method ledger (`docs/FIDELITY.md` §3):', '']
    for meth, cats in sorted(ad['component_ledger'].items()):
        L += [f'**{meth}**', '']
        for cat in ('preserved', 'modified', 'omitted', 'new', 'other'):
            for txt in cats.get(cat, []):
                L.append(f'* [{cat}] {txt}')
        L.append('')
    for t in ad['component_tables']:
        L += [f"Component table: `{t['document']}` — {t['section']} (line {t['line']})", '']
        L += _table(['component', 'status / kind', 'category', 'notes'],
                    [(r['component'], r['status'], r['category'], r['notes']) for r in t['rows']])
    L += ['Registered methods: ' + ', '.join(f'`{k}` ({v})' for k, v in m['registered_methods'].items()), '']
    lp = m['label_policies']
    L += ['## 6. Label policies (`configs/data.yaml` `policy:`, `labels/*.py` constants)', '']
    L += _table(['policy key', 'value', 'config comment'],
                [(k, _kv(v), lp['policy_comments'].get(k, '')) for k, v in sorted((lp['policy'] or {}).items())])
    L += [f"Observation: `{_kv(lp['observation'])}`", '', 'Sensitivity profiles overriding policy / observation / labels:', '']
    L += _table(['profile', 'overrides'], [(k, _kv(v)) for k, v in sorted(lp['sensitivity_profiles'].items())])
    for mod, consts in lp['module_constants'].items():
        L += [f'`{mod}`:', ''] + [f'* `{k}` = `{_kv(v)}`' for k, v in sorted(consts.items())] + ['']
    fa = m['feature_allowlists']
    L += ['## 7. Feature allowlists', '',
          f"* `ObservedEvent` fields (the only per-event model input): `{_kv(fa.get('observed_event_fields'))}`",
          f"* `ObservedExecution` fields: `{_kv(fa.get('observed_execution_fields'))}`",
          f"* `EvalMeta` fields (reporting / splitting only, never given to models): `{_kv(fa.get('eval_meta_fields_reporting_only'))}`",
          f"* raw keys read on the model path of `core/observe.py`: `{_kv(fa['raw_keys_model_path'])}`",
          f"* raw keys read only by `eval_meta`: `{_kv(fa['raw_keys_eval_meta_only'])}`",
          f"* {fa['notes']}", '']
    for mod, consts in fa['module_constants'].items():
        L += [f'`{mod}`:', ''] + [f'* `{k}` = `{_kv(v)}`' for k, v in sorted(consts.items())] + ['']
    L += ['Per-method feature groups (class attributes of the registered forecasters):', '']
    L += [f'* `{k}`: `{_kv(v)}`' for k, v in sorted(fa['method_feature_groups'].items())] + ['']
    for rel, doc in sorted(fa['feature_definitions_docstrings'].items()):
        L += [f'Feature definition (module docstring of `{rel}`):', '', '```', doc, '```', '']
    sp = m['splits']
    L += ['## 8. Dataset split rules', '', f"Config (`configs/data.yaml` `splits:`): `{_kv(sp['config'])}`", '']
    for mod, consts in sp['module_constants'].items():
        L += [f'`{mod}`:', ''] + [f'* `{k}` = `{_kv(v)}`' for k, v in sorted(consts.items())] + ['']
    L += ['Rules (module docstring of `splits/assign.py`):', '', '```', sp['rules'], '```', '']
    mc = m['method_configs']
    L += ['## 9. Method configurations and HPO budgets', '',
          'Search budgets are equal within each method class (neural: PropHunter, DyGFormer, R-GCN; classical: the '
          'CPU methods).', '',
          f"Trials per class: `{_kv(mc.get('n_trials_by_class'))}`; identical within class: "
          f"`{_kv(mc.get('identical_n_trials_within_class'))}`; all classes consistent: **{mc['identical_n_trials']}**", '']
    L += _table(['config', 'method', 'class', 'n_trials', 'max_epochs', 'hpo seed', 'search space', 'excluded cells',
                 'ablations'],
                [(k, v['method'], (mc['hpo_budgets'].get(k) or {}).get('class', ''), v['hpo'].get('n_trials'),
                  v['hpo'].get('max_epochs'), v['hpo'].get('seed'), ', '.join(v['hpo_space_keys']),
                  '; '.join(_kv(e) for e in v.get('hpo_space_exclusions') or []), ', '.join(v['ablations']))
                 for k, v in sorted(mc['methods'].items())])
    lk = m['leakage_tests']
    L += ['## 10. Leakage tests', '', f"Test inventory (AST): {lk['test_inventory']['n_test_functions']} test functions "
          f"in {len(lk['test_inventory']['modules'])} modules. {lk['test_inventory']['note']}", '',
          'Channels of `docs/LEAKAGE_AUDIT.md` §4 and the tests they cite (existence checked by AST):', '']
    L += _table(['channel', 'prevention', 'tests (✓ exists / ✗ missing)'],
                [(c['channel'], c['prevention'], '; '.join(('✓ ' if t['exists'] else '✗ ') + t['ref'] for t in c['tests']))
                 for c in lk['channels']])
    L += ['Unresolved references: ' + (', '.join(lk['unresolved_references']) or 'none'), '',
          f"Tests matched by keyword ({', '.join(lk['keywords'])}):", '']
    L += _table(['test', 'keywords', 'cited by name in §4 (channels)', 'module cited in §4 (channels)'],
                [(t['ref'], ', '.join(t['keywords']), '; '.join(t['channels']) or '—',
                  '; '.join(t['module_cited_by_channels']) or '—') for t in lk['by_keyword']])
    L += ['Prohibited inputs (`docs/LEAKAGE_AUDIT.md` §2):', '']
    if lk['prohibited_inputs']:
        hdr = list(lk['prohibited_inputs'][0])
        L += _table(hdr, [[r.get(h, '') for h in hdr] for r in lk['prohibited_inputs']])
    ev = m['evaluation_definitions']
    L += ['## 11. Evaluation definitions (`docs/EVALUATION.md`)', '',
          f"Evaluation config: `{_kv(ev['evaluation_config'])}`", '']
    for s in ev['sections']:
        L += [f"**{s['heading']}** (line {s['line']})", '']
        L += [f'> {p}' for p in s['text']] + ([''] if s['text'] else [])
        L += [f"* **{d['term']}** — {d['definition']}" for d in s['definitions']] + ['']
    ru = m['remaining_untested']
    L += ['## 12. Remaining untested components (`docs/READINESS.md`, section "Implemented but untested")', '']
    L += [f"* {u['text']} (line {u['line']})" for u in ru['implemented_but_untested']] + ['']
    L += ['Open author decisions (`docs/READINESS.md`, decisions table):', '']
    if ru['open_author_decisions']:
        hdr = list(ru['open_author_decisions'][0])
        L += _table(hdr, [[r.get(h, '') for h in hdr] for r in ru['open_author_decisions']])
    L += ['## 13. Documents', '']
    L += _table(['document', 'title', 'sections'], [(d['path'], d['title'], '; '.join(d['sections'])) for d in m['documents']])
    L += ['## 14. Files', '']
    L += _table(['path', 'role', 'lines', 'bytes', 'sha256'],
                [(f['path'], f['role'], f['lines'], f['size'], f['sha256']) for f in files['files']])
    return '\n'.join(L).rstrip() + '\n'


# ======================================================================================= I/O
def dumps(m: Dict[str, Any]) -> str:
    return json.dumps(m, sort_keys=True, indent=1, ensure_ascii=False) + '\n'


def write(m: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pj, pm = out_dir / 'AUDIT_MANIFEST.json', out_dir / 'AUDIT_MANIFEST.md'
    pj.write_text(dumps(m), encoding='utf-8')
    pm.write_text(render_markdown(m), encoding='utf-8')
    return pj, pm


def check(root: Path, manifest_path: Path) -> Dict[str, List[str]]:
    """Files changed / missing / added since the manifest was written (hashes only)."""
    root = Path(root).resolve()
    m = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    listed = {f['path']: f['sha256'] for f in m['files']['files']}
    now = {_rel(p, root): p for p in iter_files(root)}
    changed = sorted(r for r, h in listed.items() if r in now and hashlib.sha256(now[r].read_bytes()).hexdigest() != h)
    missing = sorted(r for r in listed if r not in now)
    added = sorted(r for r in now if r not in listed)
    return {'changed': changed, 'missing': missing, 'added': added}


def main(argv: Optional[Sequence[str]] = None) -> int:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', type=Path, default=here, help='the forecasting package directory')
    ap.add_argument('--out-dir', type=Path, default=None, help='default: <root>/docs')
    ap.add_argument('--date', default=None, help='generation date (default: today, UTC)')
    ap.add_argument('--official-root', type=Path, default=DEFAULT_OFFICIAL_ROOT)
    ap.add_argument('--check', action='store_true', help='report files changed since the manifest was written')
    ap.add_argument('--manifest', type=Path, default=None, help='manifest to check (default: <root>/docs/AUDIT_MANIFEST.json)')
    a = ap.parse_args(argv)
    root = a.root.resolve()
    if a.check:
        mp = a.manifest or root / OUTPUTS[0]
        res = check(root, mp)
        for k in ('changed', 'missing', 'added'):
            for r in res[k]:
                print(f'{k}: {r}')
        n = sum(len(v) for v in res.values())
        print(f'{n} difference(s) against {mp}')
        return 1 if n else 0
    date = a.date or _dt.datetime.now(_dt.timezone.utc).date().isoformat()
    m = build_manifest(root, date, a.official_root)
    pj, pm = write(m, a.out_dir or root / 'docs')
    print(f'wrote {pj} and {pm} ({m["files"]["summary"]["n_files"]} files, tree {m["files"]["summary"]["tree_sha256"][:12]})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
