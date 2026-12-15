from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
FINAL=HERE.parent
ROOT=FINAL.parents[1]
SRC=FINAL/'m2_root_cause_investigation_20261130'
OUT=SRC/'out'
CP=FINAL/'calibration_v3/out_v44'
INDEX=ROOT/'analysis/measurement_validation/.cache/trace_index.jsonl'
DIMS=('assertions','decisions','actions','outcomes')
def rows(path):
    with open(path) as stream:
        for line in stream:
            yield json.loads(line)
def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
