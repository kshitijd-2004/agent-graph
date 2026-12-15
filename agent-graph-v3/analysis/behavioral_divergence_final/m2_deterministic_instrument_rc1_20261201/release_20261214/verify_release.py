"""Release checks for m2d-1.0.0-rc1 (read-only).

    python3.11 -B verify_release.py                 static checks of this checkout
    python3.11 -B verify_release.py RUN_DIR         + compare RUN_DIR/out with the Dec-14 reference outputs

Static: the 37 implementation files hash to release_20261214/provenance.json (implementation_digest included);
every fixture manifest under specroot resolves; external inputs present / matching EXTERNAL_INPUTS.json.
Run: every scientific output of RUN_DIR/out against output_manifest.json.  inputs_manifest.json and
provenance.json are reported separately: they hash the raw inputs, which differ in bytes from the Dec-14 tree
(excluded hashed-only files, 298 SciFact manifests in db1f4a60 formatting), so they are not expected to match."""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = HERE.parents[3]
sys.path.insert(0, str(PKG))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    fail = 0
    prov = json.load(open(HERE / 'provenance.json'))
    impl = {k: sha(REPO / k) if (REPO / k).is_file() else None for k in prov['implementation_sha256']}
    mism = [k for k, v in impl.items() if v != prov['implementation_sha256'][k]]
    from m2d import detio  # the package's own canonical JSON, as used by pipeline.manifests()
    digest = hashlib.sha256(detio.dumps(impl).encode()).hexdigest()
    print(f'implementation files {len(impl)}, mismatches {len(mism)}', mism or '')
    print('implementation_digest', 'MATCH' if digest == prov['implementation_digest'] else 'DIFF', digest[:16])
    fail += bool(mism) + (digest != prov['implementation_digest'])
    sr = REPO / 'analysis/bnd_v41_cw_swe200_provisional/specroot'
    links = sorted(sr.iterdir()) if sr.is_dir() else []
    unresolved = [p.name for p in links if not (p / 'manifest.json').is_file()]
    print(f'specroot entries {len(links)}, unresolved {len(unresolved)}', unresolved[:5])
    fail += (len(links) != 903) + bool(unresolved)
    ext = json.load(open(HERE / 'EXTERNAL_INPUTS.json'))
    for e in ext['corpus_specific_inputs'] + [x for x in ext['excluded_repository_files'] if x['use'].startswith('READ')]:
        p = REPO / e['path']
        st = 'absent (stage with stage_external_inputs.py)' if not p.is_file() else ('ok' if sha(p) == e['sha256'] else 'SHA-DIFF')
        print(f'required external input: {st:12s} {e["path"]}')
    if len(sys.argv) > 1:
        out = Path(sys.argv[1]) / 'out'
        ref = json.load(open(HERE / 'output_manifest.json'))
        for name, h in sorted(ref.items()):
            p = out / name
            got = sha(p) if p.is_file() else None
            tag = 'IDENTICAL' if got == h else ('absent' if got is None else 'DIFFERENT')
            prov_like = name in ('inputs_manifest.json', 'provenance.json')
            print(f'{"(input hashes) " if prov_like else ""}{tag:9s} {name}')
            fail += (tag != 'IDENTICAL') and not prov_like
    print('RESULT', 'PASS' if not fail else f'FAIL ({fail})')
    sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
