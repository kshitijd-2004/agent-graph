# m2_automated_validation_20261214: model-assisted validation of the frozen M2 instrument

The governing document is [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) (v1.1, approved and frozen on 2026-12-14; see
`PLAN_FREEZE.json` and `AMENDMENTS.md`), and every numeric constant lives in `mav/plan.py`.
Results from this package are **model-assisted**, never human-established ground truth.

| path | role | imports M2? |
|---|---|---|
| `mav/textops.py`, `mav/traceops.py` | known-answer edits (8 categories) and their consistent application to a raw trace | no |
| `mav/controls.py` | control builder: development-half sources, k1_dev / k1_qual cluster-disjoint, appended held-out index rows | no |
| `mav/prompts.py`, `mav/blinding.py`, `mav/reader.py`, `mav/tokens.py` | reader prompts / schemas, blinding scan, two-order relabelling, local vLLM client with cache, freeze | no |
| `mav/stats.py`, `mav/score.py`, `mav/plan.py`, `mav/protocol.py` | statistics, pre-specified scoring and escalation, protocol freeze / qualification | no |
| `m2ctx/sources.py` | control-source table from the frozen run | yes (read-only) |
| `m2ctx/mirror.py`, `slurm/k4_mirror.sh` | K4 mirror (frozen mirror + appended controls) and its CPU run | yes (copy) |
| `m2ctx/score_controls.py` | per-row decision export, control calls, paired baselines, invariance | yes (read-only) |
| `m2ctx/packets.py` | known-answer packets and the v3 / pilot draws (s80 renderer and design) | yes (read-only) |
| `m2ctx/sensitivity.py` | B frontier (with 0.20), calls by budget and reference pair, agreement | yes (read-only) |
| `slurm/read.sbatch` | serve one reader (v45 stack) and read one set / pass | no |
| `decoding/*.json` | the two candidate decoding configurations per reader | — |
| `tests/test_mav.py` | 33 unit tests (no instrument, no GPU, no corpus) | — |

Outputs never go into this directory: they are written under `/work/nvme/biha/kdhande_m2_validation_20261214/`.

**Run sequence:** ANALYSIS_PLAN.md §14.

**State on 2026-12-14:**
* The tooling is complete and the unit tests pass.
* Mechanical dry runs used the older rc1 freeze (`/work/nvme/biha/kdhande_m2d_rc1/freeze3/run1`):
  * source export: 2,679 groups, 1,272 in the development half, every one with a paired baseline row;
  * control construction: 96 controls with a throwaway salt;
  * decision export: 65,330 rows, unique keys.
* No reader has read anything, no M2 call on a control exists, and no sealed key has been opened.
* Waiting for the corpus session's final freeze.

```bash
python3.11 -B -m pytest -q -p no:cacheprovider tests/
```
