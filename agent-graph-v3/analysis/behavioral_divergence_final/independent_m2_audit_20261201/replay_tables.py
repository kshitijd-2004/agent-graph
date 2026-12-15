"""Computational repeatability check of secondary tables using isolated script copies.
Separate from the independent checks. Symlink only immutable inputs for each job."""
from inputs import *
import tempfile,shutil,subprocess,os,sys,math
from concurrent.futures import ThreadPoolExecutor
def check(script,output,dependencies):
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        tmp=Path(temp)
        shutil.copytree(SRC/'scripts',tmp/'scripts',ignore=shutil.ignore_patterns('__pycache__'))
        dest=tmp/'out';dest.mkdir()
        for name in dependencies: (dest/name).symlink_to(OUT/name)
        p=subprocess.run([sys.executable,'-B',str(tmp/'scripts'/(script+'.py'))],cwd=ROOT,env={**os.environ,'PYTHONHASHSEED':'0','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True)
        if p.returncode:return dict(error=p.stderr[-1200:])
        a=json.load(open(dest/output));b=json.load(open(OUT/output))
        return dict(exact_parsed_json=(a==b),output=output)
if __name__=='__main__':
    jobs={
        'workflow_signature':[], # raw data independently scanned in raw.py
        'evidence_summary':['evidence_inventory.jsonl'],
        'campaign_confound':['workflow_signature.jsonl'],
        'drift_test':['workflow_signature.jsonl','campaign_confound_rows.json'],
        'frame_defects_and_localization':['evidence_inventory.jsonl'],
        'label_construct_analysis':[],'discrete_calibration_power':[],
        'missing_mass':['workflow_signature.jsonl'],
        'analyze_counts':['count_score_rows.jsonl'],
        'lfdr_by_count':['count_score_rows.jsonl'],
        'final_instrument_eval':['count_score_rows.jsonl','payload_adoption.jsonl'],
        'pooled_conformal_and_labels':['exchangeability_rank_rows.jsonl']}
    jobs.pop('workflow_signature')
    aliases={'analyze_counts':'count_resolution_study','campaign_confound':'campaign_confound_rows'}
    with ThreadPoolExecutor(3) as ex:
        futures={k:ex.submit(check,k,aliases.get(k,k)+'.json',v) for k,v in jobs.items()}
        save('secondary_repeatability.json',{k:f.result() for k,f in futures.items()})
