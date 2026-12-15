# AgentProp forecasting: references, pinned revisions, licensing

**Scope.** This file lists the papers, official code, and installed software for the AgentProp forecasting framework. The framework forecasts future downstream-divergence alarms in multi-agent LLM execution traces. The methods are Independent Cascade, XGBoost, R-GCN, DyGFormer, and the TGN-based PropHunter. Text-embedding models are not covered here (see the last section).

**Check date.** Every check was run on 2026-12-02.

**How it was verified.** Metadata comes from machine-readable primary sources, fetched with `curl`:
- Crossref `api.crossref.org/works/<DOI>` and the arXiv API `export.arxiv.org/api/query`.
- NeurIPS proceedings pages, using their `citation_*` meta tags.
- OpenReview API, the jmlr.org volume index, and the PMLR v119 index.
- GitHub REST API `api.github.com/repos/...` and `.../commits/<default_branch>`, called without authentication.
- Local `git` and `importlib.metadata` for clones and installed packages.

Two sources were blocked. DBLP (`dblp.org`, `dblp.uni-trier.de`, `dblp.dagstuhl.de`) served a bot-challenge page, so no DBLP record was read. `link.springer.com` served a client challenge or a login redirect. Semantic Scholar (`api.semanticscholar.org`) was used only as a secondary cross-check.

**Status values.** VERIFIED means every listed field was confirmed in at least one primary source. PARTIALLY VERIFIED names the fields that were not confirmed. NOT VERIFIED gives the reason.

## 1. Papers

| ID | Authors; title | Venue, year, volume/pages | DOI / arXiv | Checked (2026-12-02) | Status |
|---|---|---|---|---|---|
| P1 | David Kempe, Jon Kleinberg, Éva Tardos; *Maximizing the spread of influence through a social network* | Proc. 9th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining (KDD '03, Washington, D.C.), ACM, pp. 137–146, 2003 | DOI 10.1145/956750.956769; no arXiv | api.crossref.org/works/10.1145/956750.956769 | VERIFIED |
| P2 | Tianqi Chen, Carlos Guestrin; *XGBoost: A Scalable Tree Boosting System* (Crossref: title "XGBoost", subtitle "A Scalable Tree Boosting System") | Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining (KDD '16, San Francisco), ACM, pp. 785–794, 2016 | DOI 10.1145/2939672.2939785; arXiv 1603.02754 (v3; arXiv doi field gives the same DOI) | Crossref DOI; arXiv API | VERIFIED |
| P3 | Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov, Max Welling; *Modeling Relational Data with Graph Convolutional Networks* | In *The Semantic Web: 15th International Conference, ESWC 2018, Heraklion, Crete, Greece, June 3–7, 2018, Proceedings* (eds. Gangemi et al.), Lecture Notes in Computer Science, Springer, Cham, pp. 593–607, 2018 | DOI 10.1007/978-3-319-93417-4_38 (book DOI 10.1007/978-3-319-93417-4; ISBN 978-3-319-93416-7 print / 978-3-319-93417-4 online; LNCS ISSN 0302-9743); arXiv 1703.06103 (v4) | Crossref chapter + book DOIs; arXiv API; OpenAlex; Open Library | PARTIALLY VERIFIED: the **LNCS volume number** is not given by Crossref, OpenAlex, or Open Library, and Springer was blocked. The commonly cited "vol. 10843" is UNVERIFIED (from memory). |
| P4 | Matthias Fey, Jan Eric Lenssen; *Fast Graph Representation Learning with PyTorch Geometric* | arXiv preprint; arXiv comment: "ICLR 2019 (RLGM Workshop)", 2019 | arXiv 1903.02428 (v3) | arXiv API | VERIFIED (as an arXiv preprint with that workshop comment) |
| P5 | Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, Michael Bronstein; *Temporal Graph Networks for Deep Learning on Dynamic Graphs* | arXiv preprint, 2020 (v1 2020-06-18, v3 2020-10-09). The arXiv record has no journal_ref or comment. Listed among the accepted papers of the **ICML 2020 Workshop "Graph Representation Learning and Beyond (GRL+)"**. **Not** in the ICML 2020 main proceedings (PMLR v119). | arXiv 2006.10637; no DOI other than arXiv's 10.48550 DOI | arXiv API; grlplus.github.io/papers/ and grlplus.github.io ("ICML 2020 Workshop"); proceedings.mlr.press/v119/ (1,084 entries, title absent); Semantic Scholar (arXiv only) | VERIFIED |
| P6 | Le Yu, Leilei Sun, Bowen Du, Weifeng Lv; *Towards Better Dynamic Graph Learning: New Architecture and Unified Library* (DyGFormer / DyGLib) | NeurIPS 2023 (main conference track), *Advances in Neural Information Processing Systems* 36, pp. 67686–67700 | DOI 10.52202/075280-2960 (Crossref-registered); **arXiv 2303.13047** (v3, comment "Accepted at NeurIPS 2023, Camera Ready Version") | proceedings.neurips.cc/paper_files/paper/2023/hash/d611019afba70d547bd595e8a4158f55-Abstract-Conference.html; Crossref; arXiv API | VERIFIED |
| P7 | Farimah Poursafaei, Shenyang Huang, Kellin Pelrine, Reihaneh Rabbany; *Towards Better Evaluation for Dynamic Link Prediction* | NeurIPS 2022 Datasets and Benchmarks Track, *Advances in Neural Information Processing Systems* 35, pp. 32928–32941 | DOI 10.52202/068431-2386; arXiv 2207.10128 (v2) | proceedings.neurips.cc/paper_files/paper/2022/hash/d49042a5d49818711c401d34172f9900-Abstract-Datasets_and_Benchmarks.html; Crossref; arXiv API | VERIFIED |
| P8 | Shenyang Huang, Farimah Poursafaei, Jacob Danovitch, Matthias Fey, Weihua Hu, Emanuele Rossi, Jure Leskovec, Michael Bronstein, Guillaume Rabusseau, Reihaneh Rabbany; *Temporal Graph Benchmark for Machine Learning on Temporal Graphs* | NeurIPS 2023 Datasets and Benchmarks Track, *Advances in Neural Information Processing Systems* 36, pp. 2056–2073 | DOI 10.52202/075280-0099; arXiv 2307.01026 (v2) | proceedings.neurips.cc/paper_files/paper/2023/hash/066b98e63313162f6562b35962671288-Abstract-Datasets_and_Benchmarks.html; Crossref; arXiv API | VERIFIED |
| P9 | Seyed Mehran Kazemi, Rishab Goel, Kshitij Jain, Ivan Kobyzev, Akshay Sethi, Peter Forsyth, Pascal Poupart; *Representation Learning for Dynamic Graphs: A Survey* | *Journal of Machine Learning Research* 21(70):1–73, 2020 | no DOI (JMLR); arXiv 1905.11485 (v2, journal_ref "JMLR, Vol 21, Pages 1-73, 2020") | jmlr.org/papers/v21/ (entry 19-447); arXiv API | VERIFIED |
| P10 | Antonio Longa, Veronica Lachi, Gabriele Santin, Monica Bianchini, Bruno Lepri, Pietro Liò, Franco Scarselli, Andrea Passerini; *Graph Neural Networks for temporal graphs: State of the art, open challenges, and opportunities* (OpenReview capitalizes it as title case) | *Transactions on Machine Learning Research* (TMLR), 2023 (OpenReview venue "Accepted by TMLR", publication date 2023-08-19) | OpenReview forum pHCdMat0gI; arXiv 2302.01018 (v4) | api2.openreview.net notes search; arXiv API | VERIFIED |
| P11 | Cheng Li, Jiaqi Ma, Xiaoxiao Guo, Qiaozhu Mei; *DeepCas: An End-to-end Predictor of Information Cascades* | Proc. 26th Int. Conf. on World Wide Web (WWW '17, Perth), IW3C2, pp. 577–586, 2017 | DOI 10.1145/3038912.3052643; arXiv 1611.05373 (v1) | Crossref; arXiv API | VERIFIED |
| P12 | Fan Zhou, Xovee Xu, Goce Trajcevski, Kunpeng Zhang; *A Survey of Information Cascade Analysis: Models, Predictions, and Recent Advances* | *ACM Computing Surveys* 54(2), Article 27, 36 pp. (Crossref pages 1–36), 2021 | DOI 10.1145/3433000; arXiv 2005.11041 (v3) | Crossref; arXiv API (journal_ref gives Article 27) | VERIFIED |
| P13 | Xiaofeng Gao, Zhenhao Cao, Sha Li, Bin Yao, Guihai Chen, Shaojie Tang; *Taxonomy and Evaluation for Microblog Popularity Prediction* (a taxonomy/survey with an empirical comparison) | *ACM Transactions on Knowledge Discovery from Data* 13(2), pp. 1–40, 2019 | DOI 10.1145/3301303 | Crossref | VERIFIED |
| P14 | Nuno Moniz, Luís Torgo; *A review on web content popularity prediction: Issues and open challenges* | *Online Social Networks and Media* 12, pp. 1–20, 2019 (Elsevier) | DOI 10.1016/j.osnem.2019.05.002 | Crossref | VERIFIED |

**Independent Cascade (P1).** There is no official code, and none is expected: IC is a diffusion model defined in the paper. Our implementation is written from the paper.

## 2. Official code and pinned revisions

The HEAD values are the default-branch HEAD reported by the GitHub API on 2026-12-02. Local clones are under `/work/nvme/biha/kdhande_forecasting/official/`. "Clean" means `git status --porcelain` returned nothing.

| ID | Repository (paper) | License (GitHub API / local file) | Default-branch HEAD at check | Local clone @ HEAD | Match | Notes |
|---|---|---|---|---|---|---|
| C1 | github.com/dmlc/xgboost (P2) | Apache-2.0 / `LICENSE`: Apache License 2.0 text (201 lines, sha256 b96f9cea…53a6af; appendix line "Copyright (c) 2019 by Contributors") | `master` 7adb2746bfd05d31056568a1325ae0f2f151dc01, 2026-12-02T10:10:06Z, "Unify the CUDA root sum calculation. (#12921)" | `official/xgboost` @ 7adb2746bfd05d31056568a1325ae0f2f151dc01 (commit date 2026-12-02T18:10:06+08:00); clean | MATCH | **Shallow clone** (depth 50, no tags). `dmlc-core` submodule **not initialized**. The clone is **3.5.0-dev** (`python-package/xgboost/VERSION`), but the installed package is the **3.2.0** PyPI wheel (`py3-none-manylinux_2_28_aarch64`). The clone is not the source of the binary in use, so pin the 3.2.0 release for provenance. Archived: no. |
| C2 | github.com/tkipf/relational-gcn (P3, entity classification, Keras) | MIT / — | `master` 4bec1341dd46b72bf482f7ed26c2dca4533577f6, 2018-03-15T14:45:55Z, "Add comment on featureless input" | none | n/a | Archived: no. Last push 2019-07-02. Its README points to MichSchli/RelationPrediction for the link-prediction code. |
| C3 | github.com/MichSchli/RelationPrediction (P3, link prediction, TensorFlow 1.4) | MIT / — | `master` 98dcdf4eaa41b9ccb65b17b76e2d370e6b9b5e3b, 2023-03-24T16:28:10Z, "Update README.md" | none | n/a | Archived: no. |
| C4 | github.com/pyg-team/pytorch_geometric (P4; R-GCN via `RGCNConv`) | MIT / `torch_geometric-2.8.0.post1.dist-info/licenses/LICENSE` (MIT, "Copyright (c) 2023 PyG Team") | not recorded (the installed release is the pin) | n/a | n/a | `RGCNConv` source: `/u/kdhande/.local/lib/python3.11/site-packages/torch_geometric/nn/conv/rgcn_conv.py`. Archived: no. |
| C5 | github.com/twitter-research/tgn (P5; base of PropHunter) | Apache-2.0 / `LICENSE`: Apache License 2.0 text (202 lines, sha256 cfc7749b…bd30; appendix placeholder "Copyright [yyyy] [name of copyright owner]" left unfilled; file last changed in cd1530a1, 2020-08-03) | `master` d55bbe678acabb9fc3879c408fd1f2e15919667c, 2023-06-21T14:40:17Z, "Merge pull request #24 from yule-BUAA/master" | `official/tgn` @ d55bbe678acabb9fc3879c408fd1f2e15919667c; clean; full clone | MATCH | Archived: no. pushed_at 2024-05-28. The README BibTeX cites it as "ICML 2020 Workshop on Graph Representation Learning". |
| C6 | github.com/yule-BUAA/DyGLib (P6) | MIT / `LICENSE`: MIT, "Copyright (c) 2023 Yu Le" (21 lines, sha256 24d69467…d4d0; added a4713c1b, 2023-03-24) | `master` 3aacc36b94b8d2d8293d70a74fdf6d39089b4163, 2023-09-28T14:51:47Z, "update paper bibtex" | `official/DyGLib` @ 3aacc36b94b8d2d8293d70a74fdf6d39089b4163; clean; full clone | MATCH | **A license is present**, so the "no license" case does not apply. Vendoring or adapting the code is allowed under MIT if the copyright and permission notice are kept. Archived: no. |
| C7 | github.com/shenyangHuang/TGB (P8) | MIT / — | `main` 0e12151485e3a61427a783d4f39f4a19d7735f4b, 2026-11-29T17:33:10Z, "updating annoucements" | none | n/a | Archived: no. Actively maintained, so pin a commit or release if it is used. |
| C8 | github.com/fpour/DGB (P7; URL taken from the arXiv abstract) | MIT / — | not recorded | none | n/a | Default branch `main`. Last push 2023-01-24. Archived: no. |
| C9 | github.com/chengli-um/DeepCas (P11) | **None**: the API `license` is null, and `LICENSE`, `LICENSE.md`, `LICENSE.txt` all return 404 on raw.githubusercontent.com | `master` 2ee50150bbe50d5400911a4461e394bf4215a6d3, 2017-02-01T16:40:56Z, "modified readme" | none | n/a | The `readme.md` calls it "a reference implementation of DeepCas as described in the paper" and lists the four authors. The owner account has no public name, and arXiv v1 contains no code link, so its **official status is PARTIALLY VERIFIED**. With no license, default copyright applies and there is no reuse grant. It may be read for reference, but it must not be vendored, modified, or redistributed. Any DeepCas baseline has to be **reimplemented from the paper**. Torch7 (Lua) and TensorFlow code. |
| C10 | Independent Cascade (P1) | n/a | n/a | n/a | n/a | No official code (see §1). |

## 3. Software register (as installed)

- **Interpreter:** `/work/nvme/biha/kdhande_forecasting/venv/bin/python`, CPython 3.11.17.
- **User site:** `~/.local/lib/python3.11/site-packages` is **enabled**. It supplies torch, torch_geometric, and numpy.
- **Isolation hazard:** running with `python -I` or `-s` hides them. With `-I`, `import xgboost` fails with `No module named 'numpy'`.
- **Version sources:** versions come from `importlib.metadata.version`. torch was also checked with `torch.__version__`.

| Package | Version | Location | License (SPDX) | License source |
|---|---|---|---|---|
| torch | 2.13.0 (dist); `__version__` 2.13.0+cu130; `torch.version.cuda` 13.0 | ~/.local | `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT`. The top-level PyTorch LICENSE is BSD-3-Clause; the other identifiers cover bundled third-party code. | `License-Expression` metadata; `torch-2.13.0.dist-info/licenses/LICENSE` |
| torch_geometric | 2.8.0.post1 | ~/.local | MIT | `License-Expression`; dist-info LICENSE |
| numpy | 2.4.6 | ~/.local | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | `License-Expression` |
| scikit-learn | 1.9.1 | venv | BSD-3-Clause | `License-Expression`; `licenses/COPYING` |
| scipy | 1.17.1 | venv | BSD-3-Clause (inferred; no SPDX field) | The `License` field holds the full text. `LICENSE.txt` is the 3-clause BSD text, with classifier "OSI Approved :: BSD License". Bundled components have their own license files. |
| xgboost | 3.2.0 (pip wheel; `xgboost/__init__.py` in venv) | venv | Apache-2.0 | `License: Apache-2.0` field plus classifier. The dist-info ships no LICENSE file (only `sboms/auditwheel.cdx.json`). |
| PyYAML | 6.0.4 | venv | MIT | `License: MIT` field; `licenses/LICENSE` |

## 4. Discrepancies and corrections

**Errors in the task brief**
- **DyGFormer arXiv id.** arXiv 2307.01026 is the TGB paper (P8). DyGFormer is **arXiv 2303.13047** (P6), which confirms the brief author's suspicion.
- **TGN venue.** The arXiv record has no journal_ref or comment, and the paper is not in the ICML 2020 main proceedings (PMLR v119). It appears only in the accepted papers of the ICML 2020 GRL+ workshop. "ICML 2020" as a main-conference citation is wrong. Cite it as an arXiv preprint, optionally noting the workshop.
- **TGB title.** The title is "Temporal Graph Benchmark for Machine Learning on **Temporal** Graphs", not "...on Graphs".
- **Zhou et al. survey authors.** There are four authors: Zhou, Xu, Trajcevski, Zhang. **"Zhong" is not an author** according to Crossref or arXiv.
- **DyGLib license.** DyGLib has an MIT license, both in the clone and per the GitHub API, so the "no license" consequence does not apply to it. It does apply to DeepCas (C9).
- **Package versions.** torch_geometric is 2.8.0.post1, not "2.8". torch's distribution version is 2.13.0, and `+cu130` appears only in `torch.__version__`.
- **xgboost clone vs. installed package.** The clone is 3.5.0-dev master; the installed package is 3.2.0. The clone pin and the installed version are different artifacts.

**License notes**
- **DeepCas:** no license, so no reuse rights; reimplement it.
- **Everything else:** MIT or Apache-2.0. For the Apache-2.0 projects (xgboost, tgn), any vendored or modified files must keep the LICENSE text and carry notices stating what was changed. The tgn LICENSE appendix has an unfilled copyright placeholder. This does not change the grant, but attribute "twitter-research/tgn" explicitly.

## 5. Manuscript bibliography audit (read-only)

**Files checked**
- Directory: `/u/kdhande/agent-graph/agent-graph-v3/ICLR2027_MAGRAPH_Bench_Condensed/`.
- `iclr2027_conference.tex:67` has `\bibliography{iclr2027_conference,refs_added}`.
- All 5 audited keys, plus `li2017deepcas`, `kumar2019jodie`, and `xu2020tgat`, are defined **only in `refs_added.bib`**.
- **No duplicate keys** exist across the two .bib files (case-insensitive check).
- All of these keys resolve in `iclr2027_conference.bbl`, and `iclr2027_conference.blg` has no warnings.
- The `refs_added.bib` header says "AUTHOR: please verify each entry before submission."

Entries as found, from `refs_added.bib`:
```bibtex
@inproceedings{kempe2003maximizing, title = {Maximizing the Spread of Influence through a Social Network},
  author = {Kempe, David and Kleinberg, Jon and Tardos, {\'E}va},
  booktitle = {Proceedings of the Ninth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages = {137--146}, year = {2003} }
@inproceedings{chen2016xgboost, title = {{XGBoost}: A Scalable Tree Boosting System}, author = {Chen, Tianqi and Guestrin, Carlos},
  booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages = {785--794}, year = {2016} }
@inproceedings{schlichtkrull2018rgcn, title = {Modeling Relational Data with Graph Convolutional Networks},
  author = {Schlichtkrull, Michael and Kipf, Thomas N. and Bloem, Peter and van den Berg, Rianne and Titov, Ivan and Welling, Max},
  booktitle = {The Semantic Web: 15th International Conference, ESWC 2018}, pages = {593--607}, year = {2018} }
@article{rossi2020tgn, title = {Temporal Graph Networks for Deep Learning on Dynamic Graphs},
  author = {Rossi, Emanuele and Chamberlain, Ben and Frasca, Fabrizio and Eynard, Davide and Monti, Federico and Bronstein, Michael},
  journal = {arXiv preprint arXiv:2006.10637}, year = {2020} }
@inproceedings{yu2023dygformer, title = {Towards Better Dynamic Graph Learning: New Architecture and Unified Library},
  author = {Yu, Le and Sun, Leilei and Du, Bowen and Lv, Weifeng},
  booktitle = {Advances in Neural Information Processing Systems}, year = {2023} }
```
(The fields are reflowed here to save space; their values are verbatim.)

| Key | Discrepancies vs. verified record |
|---|---|
| kempe2003maximizing | The title, 3 authors, booktitle (matches Crossref container-title), pages 137–146, and year 2003 all match. The title differs only in capitalization. **Missing:** `doi = {10.1145/956750.956769}` and publisher (ACM). No error. |
| chen2016xgboost | The title (title + subtitle), authors, booktitle, pages 785–794, and year all match. **Missing:** `doi = {10.1145/2939672.2939785}`. No error. |
| schlichtkrull2018rgcn | The title, all 6 authors in order, pages 593–607, and year all match. The **booktitle is truncated** (full: "...ESWC 2018, Heraklion, Crete, Greece, June 3–7, 2018, Proceedings"). **Missing:** series (Lecture Notes in Computer Science), publisher (Springer), and `doi = {10.1007/978-3-319-93417-4_38}`. Do not add an LNCS volume number until it has been verified (see §6). No outright error. |
| rossi2020tgn | `@article` with `journal = {arXiv preprint arXiv:2006.10637}` agrees with the verified record: there is no archival venue, and **it is not mis-cited as ICML**. The authors match arXiv. Optional: note the ICML 2020 GRL+ workshop. No error. |
| yu2023dygformer | The title, 4 authors, venue (NeurIPS main track, booktitle form), and year match. **Missing:** volume 36, pages 67686–67700, and optionally `eprint = {2303.13047}` or DOI 10.52202/075280-2960. The bib does not carry the wrong arXiv id 2307.01026. No error. |
| *(adjacent)* li2017deepcas | The title, 4 authors, booktitle, pages 577–586, and year 2017 match Crossref. **Missing:** DOI 10.1145/3038912.3052643. |
| *(adjacent)* kumar2019jodie | Matches Crossref DOI 10.1145/3292500.3330895: title, 3 authors, pages 1269–1278, year 2019. Crossref writes "Knowledge Discovery & Data Mining" where the bib has "and", a trivial difference. **Missing:** DOI. |
| *(adjacent)* xu2020tgat | The title and 5 authors match the OpenReview ICLR 2020 submission `rJeW1yHYwH`. The acceptance decision was NOT VERIFIED because the OpenReview API returned a challenge. |

**Entries absent from both .bib files.** There are no entries for Poursafaei et al. 2022 (P7), Huang et al. 2023 TGB (P8), any cascade or popularity survey (P12–P14), Kazemi 2020 (P9), Longa 2023 (P10), or Fey & Lenssen 2019 (P4). The P4 entry is only needed if R-GCN is run through PyG's `RGCNConv`. DeepCas **is** present, as `li2017deepcas`.

**Where the keys are cited (compiled sources)**
- `sec/related.tex:24`: `\citep{kempe2003maximizing,li2017deepcas}`
- `sec/related.tex:26`: `\citep{kumar2019jodie,xu2020tgat,rossi2020tgn,yu2023dygformer}`
- `sec/prophunter.tex:62`: `kempe2003maximizing`
- `sec/prophunter.tex:64`: `chen2016xgboost`
- `sec/prophunter.tex:65`: `schlichtkrull2018rgcn`
- `sec/prophunter.tex:66`: `rossi2020tgn`
- `sec/prophunter.tex:67`: `yu2023dygformer`

Older uncompiled copies also cite these keys: `reports/sources_before_provisional/sec/related.tex:28,30` and `reports/sources_before_provisional/sec/prophunter.tex:54,56–59`. `master_snapshot_20261202/` contains no citations of these keys.

## 6. Not verified

- **LNCS volume number of the ESWC 2018 proceedings (P3).** Crossref, OpenAlex, and Open Library leave it out, and link.springer.com returned a challenge or login redirect. "10843" is unverified.
- **DBLP records for every entry.** The DBLP search API and its mirrors returned a bot-challenge page. Venues were confirmed from primary sources instead (Crossref, NeurIPS proceedings, JMLR, OpenReview, PMLR, the GRL+ workshop site).
- **Official status of github.com/chengli-um/DeepCas (C9).** The repository describes itself as a reference implementation, but the owner's identity was not confirmed.
- **HEAD commits of pyg-team/pytorch_geometric (C4) and fpour/DGB (C8).** These were not fetched, to stay within the unauthenticated GitHub API budget. Their licenses were verified.
- **ICLR 2020 acceptance of TGAT (`xu2020tgat`, adjacent to scope).** The OpenReview decision endpoint returned a challenge.

## 7. Audit-preparation checks (2026-12-02)

**Canonical citations used by the package** (machine-checked by `scripts/audit_manifest.py`,
section `references.key_references`):
- **DyGFormer**: Yu, Sun, Du, Lv, NeurIPS 2023, **arXiv:2303.13047** (P6).
  The TGB paper (P8) is arXiv 2307.01026; it is never cited for DyGFormer in this package. Every
  occurrence of the TGB id is a TGB entry or a correction note (the manifest's citation scan lists them).
- **TGN**: Rossi et al. 2020, **arXiv:2006.10637**, an arXiv preprint.
  Venue: the ICML 2020 Workshop on Graph Representation Learning and Beyond (GRL+);
  not part of the main ICML proceedings (PMLR v119) (P5).

**TGN paper text vs official code (message function and aggregation order).** Checked in the arXiv
v3 PDF (text extracted with `pdftotext`): §3.1 defines the message `m_i(t) = msg_s(s_i(t−), s_j(t−),
Δt, e_ij(t))` (eq. 1) and the aggregate `m̄_i(t) = agg(m_i(t_1), …, m_i(t_b))` (eq. 3), and
Algorithm 1 computes `m ← msg(m_raw)` (line 5) before `m̄ ← agg(m)` (line 6); the paper uses the
identity message function "in all experiments". The official code at d55bbe6 aggregates the raw
messages and applies `compute_message` afterwards (`model/tgn.py`, `update_memory` and
`get_updated_memory`). The orders coincide for identity messages and for `last` aggregation.
PropHunter follows the paper (`PROPHUNTER_SPEC.md` §2.2; `FIDELITY.md` §5).

**Corrections needed outside the package** (not edited; read-only check of
`ICLR2027_MAGRAPH_Bench_Condensed/`):
- `sec/prophunter.tex:65–67` lists "temporal graph networks, with TGN as the primary and DyGFormer
  as an additional competitor" next to PropHunter. Under the approved decision (PropHunter is the
  faithful TGN adaptation; no separate vanilla TGN), TGN should appear once, as PropHunter, with
  DyGFormer as the temporal-graph competitor.
- `refs_added.bib:37–42` (`rossi2020tgn`): the arXiv-preprint form is correct; optionally add
  `note = {ICML 2020 Workshop on Graph Representation Learning and Beyond (GRL+)}`; do not cite it
  as a main-conference paper.
- `refs_added.bib:44–49` (`yu2023dygformer`): venue and year are correct; add `volume = {36}`,
  `pages = {67686--67700}` and `eprint = {2303.13047}` (or DOI 10.52202/075280-2960).
- Project notes listing TGN as a separate primary baseline (`REVISION_REPORT_20261202.md:80`,
  `MANUSCRIPT_CONDENSATION_REPORT.md:225`) predate the decision.

## Content encoders

Selection rationale, benchmarks and validation: `ENCODERS.md`.  Model metadata (commit SHA,
license tag, parameter count) comes from `https://huggingface.co/api/models/<id>` on 2026-12-02.
Papers were checked with the arXiv API (title, first authors, dates).  Weights at the pinned
revisions are cached in `/work/nvme/biha/kdhande_forecasting/hf_cache` (only the default and the
fallback).

| ID | Item | Pinned revision / version | License | Verified via | Status |
|---|---|---|---|---|---|
| E1 | Model `Qwen/Qwen3-Embedding-0.6B` (**default** encoder), 595,776,512 params (BF16), 1024-d, 32k context | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Apache-2.0 (Hub license tag) | HF API; `config.json`; card reference example reproduced (fp32, max diff 4.2e-7) | VERIFIED |
| E2 | Paper: Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, et al., *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models* | arXiv 2506.05176 (v1 2025-06-05; v3 used for scores) | arXiv preprint | arXiv API (title, author order, date); arXiv HTML v3 Tables 3 and 5 (MTEB-Eng v2 70.70, CMTEB 66.33, MTEB(code, v1) 75.41, MMTEB 64.33) | VERIFIED (preprint, no archival venue) |
| E3 | Model `Alibaba-NLP/gte-modernbert-base` (**fallback**), 149,014,272 params (F16), 768-d, 8192 context | `e7f32e3c00f91d699e8c43b53106206bcc72bb22` | Apache-2.0 (Hub license tag) | HF API; card reference example reproduced (max diff 3.4e-5 on the ×100 scale) | VERIFIED |
| E4 | Paper (cited by the E3 card): Xin Zhang, Yanzhao Zhang, Dingkun Long, Wen Xie, et al., *mGTE: Generalized Long-Context Text Representation and Reranking Models for Multilingual Text Retrieval* | arXiv 2407.19669, comment "Camera-ready version of EMNLP 2024: Industry Track" | n/a | arXiv API | PARTIALLY VERIFIED (EMNLP Industry pages / ACL Anthology id not fetched) |
| E5 | Paper (backbone of E3): Benjamin Warner, Antoine Chaffin, Benjamin Clavié, Orion Weller, et al., *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* (ModernBERT) | arXiv 2412.13663 (2024-12-18) | n/a | arXiv API | VERIFIED as a preprint (venue not checked) |
| E6 | `transformers` / `tokenizers` / `safetensors` / `huggingface_hub` / `brotli` | 5.25.1 / 0.23.3 / 0.8.0 / 2.5.0 / 1.2.1 (venv) | Apache-2.0 ×4 (`License` field "Apache 2.0 License" / OSI classifier "Apache Software License" / "Apache-2.0"); brotli MIT | `importlib.metadata` version + License / Classifier fields | VERIFIED |
| E7 | Alternatives registered but not default: `BAAI/bge-m3` @5617a9f61b028005a4858fdac845db406aefb181 (MIT); `intfloat/e5-base-v2` @f52bf8ec8c7124536f0efb74aca902b2995e5bcd (MIT); `sentence-transformers/all-MiniLM-L6-v2` @1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (Apache-2.0) | as listed | Hub license tags | HF API | metadata VERIFIED; weights not downloaded |
| E8 | Rejected for licensing: `Salesforce/SFR-Embedding-Code-400M_R` @cb950dc80d677c6fdc00f56c8ddd20ca2642c59e | n/a | **CC-BY-NC-4.0**, card: "for research purposes only" | HF API; model card | VERIFIED |
