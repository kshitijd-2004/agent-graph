# External inputs

Seven files that must not be in a public repository. The code reads them from the directory in `AGENTPROP_INPUTS` and refuses a directory inside any git
repository.

| file | content | why it is not here |
|---|---|---|
| `tasks.jsonl.gz` | the task files exactly as used for grading, one per line | **gold answers** |
| `qwen_runs.jsonl.gz` | one record per run of the first corpus: grade, final verdicts, wiring, dates, digests | per-run grades; with a correct grade, the verdicts are gold answers |
| `qwen_references.json.gz` | the three benign runs each perturbed run was compared with | belongs to the same evaluation |
| `llama_expected.jsonl.gz` | one digest per run of our extraction of the second corpus (its final collection, README.md) | allows checking without showing a grade |
| `expected/results_qwen_published.json`, `expected/results_qwen.json` | reference results of the first model | unpublished results |
| `expected/comparability.txt` | our comparison of the two corpora | unpublished results |

## Get them (recommended)

The authors share the directory with collaborators directly, over the project's storage. Their message gives the location. Then:

```bash
export AGENTPROP_INPUTS=/the/location/from/the/message       # reading it there is enough; a private copy works too
python make_inputs.py verify                                 # must end with: external inputs OK
```

`inputs.sha256` lists the checksum of every file's content (for `.gz` files, of the uncompressed content).

If you copy the directory, keep the copy readable only for you, outside any git repository and outside shared or synchronized folders.

## Rebuild them

Three files can be rebuilt by someone who has the original task folders and the first corpus:

```bash
export AGENTPROP_INPUTS=/a/new/directory/outside/the/repository
python make_inputs.py tasks --task-root DIR                                 # DIR/<folder>/<task>/manifest.json, folders as in task_groups.tsv
python make_inputs.py qwen  --index INDEX.jsonl --references REFS.jsonl     # INDEX: trace_id and path of every run
```

Each command ends by verifying all files. `tasks.jsonl.gz` only passes if the task folders are in exactly the state used for grading, so ask the authors which state that is.

`llama_expected.jsonl.gz` and `expected/` cannot be rebuilt on purpose: they are our results, and yours are compared with them. Get them from the authors.
