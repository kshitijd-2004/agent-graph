# Second-model replication package, version 1.1.0

Do the faults that cost one model the task also cost a second model the task? This package answers that on a second corpus of AgentProp runs (Llama-3.3-70B) with the same graders and
the same rules as for the first (Qwen2.5-72B). It needs no GPU and nothing else from this repository.

**This repository is public. It contains code, rules and documentation only.** Gold answers, per-run grades and reference results are external inputs: see `INPUTS.md`. Never commit them.

## Quick start

Python 3.10 or newer with `numpy` and `pytest`.

```bash
git clone --single-branch --branch release/llama-replication-1.1.0 https://github.com/kshitijd-2004/agent-graph.git llama-replication
cd llama-replication/agent-graph-v3/replication/llama_m3

export AGENTPROP_INPUTS=/path/to/the/external/inputs      # outside the clone; INPUTS.md says how to get them
export LLAMA_INDEX=/path/to/the/corpus/index.jsonl        # one JSON object per run, with trace_id and trace_path (or path); see "Which corpus"

./run.sh check        # 1 minute.   Checksums of code and inputs, tests, and the reference numbers of the first model
./run.sh extract      # minutes.    Reads the corpus, writes out/llama_runs.jsonl.gz, compares it with our extraction run by run
./run.sh compare      # seconds.    What is comparable between the two corpora (out/comparability.txt)

cp corpus_facts.template.json out/corpus_facts.json       # fill in every field
./run.sh replicate    # seconds.    The effects, once: R1-R4, then secondary analyses S1-S3 (out/results_llama.json, out/report_llama.txt)
```

`check` ends with the line `qwen: ... perturbed runs compared`, `extract` with `OK`, `compare` with `same tables as ours: OK`. Nothing is written next to the corpus.

Without the external inputs, `python -m pytest tests graders/measurement_v6_1` still runs every test that uses invented data.

## Which corpus

The second corpus is the **final admitted collection**: review loop and branch-and-verify from the December rerun, coordinator-workers from the
coordinator-first rerun, all from one code version. `LLAMA_INDEX` must list exactly that collection; the authors' message names the index.
Earlier collections reuse the same run ids for different runs, so `extract` against the wrong index ends with many `different` runs, not `OK`.
Version 1.0.0 of this package was built on a superseded collection by mistake; use 1.1.0 and its external inputs.

Benign runs labelled one-to-many (`<task>.coord.one_to_many.<rep>.std.benign`) are extracted as a separate pool. They are the references of the
one-to-many runs in secondary analysis S1 only, never of single-origin runs, and they play no part in R1-R4.

## Please

1. **Do not change the graders or add extraction rules.** They have to be identical for both models. If the second model phrases answers in a way they miss, send us examples.
2. **Fill in `out/corpus_facts.json` before step 4.** The traces do not record these facts, and some of them decide what the numbers mean. Step 4 refuses to run without them.
3. **Run step 4 only after the authors have reviewed the output of steps 1-3 and your `corpus_facts.json`, and then once.** The rules in `RULES.md` were fixed in advance. Report the result whatever it is.
4. **Compare sizes between the models only where the fault is the same text in both corpora.** `compare` prints which those are.
5. **Keep inputs and outputs out of git.** `.gitignore` covers the usual names; the code refuses an input directory inside any git repository.

## Send back

The folder `out/`, directly to the authors and not through this repository: it contains per-run grades. If `extract` does not end with `OK`, send `out/check.json` first and wait.

## Contents

| | |
|---|---|
| `run.sh` | the commands above |
| `INPUTS.md`, `inputs.sha256`, `make_inputs.py` | the external inputs: what they are, how to get, verify or rebuild them |
| `extract.py` | step 1: one text-free record per run (grade, final verdict lines, wiring, dates, digests) |
| `check.py` | step 2, part of `extract`: compares the records with digests of ours |
| `compare_corpora.py` | step 3: comparability tables, no effects |
| `replicate.py` | step 4: task-failure effects against the benign baseline, the rules, the within-run control, the side-by-side comparison |
| `graders/measurement_v6_1/` | the corrected extractors and graders, with their tests |
| `graders/measurement_v6/` | three files of the previous version, used only by those tests |
| `task_groups.tsv` | configuration: the group of related tasks (for the intervals) and the folder of every task |
| `corpus_facts.template.json` | to copy and fill in |
| `RULES.md` | population, measure and rules; the amendment of 16 December with secondary analyses S1-S3 |

**The graders are those of measurement v6.1.** Compared with the authors' frozen copy, some names and figures in comments, documentation strings and test cases were replaced by invented ones,
because they came from real tasks. The executable code is identical, and it gives the same grade for every run of both corpora.

The instrument for divergence alarms (M2) is not included. It was built and calibrated on the first model's text and does not transfer.
