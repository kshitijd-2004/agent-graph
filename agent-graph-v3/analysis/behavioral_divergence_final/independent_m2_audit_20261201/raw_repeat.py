"""Repeat raw extractors in private temporary directories. Compare row multisets."""
from inputs import *
import tempfile,shutil,subprocess,os,sys,hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
def signature(p):
    return Counter(hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest() for r in rows(p))
def check(script,out,args):
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        d=Path(temp)
        shutil.copytree(SRC/'scripts',d/'scripts',ignore=shutil.ignore_patterns('__pycache__'))
        dest=d/'out';dest.mkdir()
        if script in ('exchangeability_rank_test','count_scores'):
            (dest/'workflow_signature.jsonl').symlink_to(OUT/'workflow_signature.jsonl')
        p=subprocess.run([sys.executable,'-B',str(d/'scripts'/(script+'.py')),*args],env={**os.environ,'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0'},capture_output=True,text=True)
        if p.returncode:return dict(error=p.stderr[-1500:])
        a=signature(dest/out);b=signature(OUT/out)
        result=dict(rows=sum(a.values()),extra=sum((a-b).values()),missing=sum((b-a).values()))
        save(script+'_repeat.json',result)
        return result
if __name__=='__main__':
    jobs=[('exchangeability_rank_test','exchangeability_rank_rows.jsonl',['0','12']),('count_scores','count_score_rows.jsonl',['12']),('workflow_signature','workflow_signature.jsonl',[]),('evidence_inventory','evidence_inventory.jsonl',[]),('payload_adoption','payload_adoption.jsonl',[])]
    with ThreadPoolExecutor(3) as pool:
        fs=[pool.submit(check,*j) for j in jobs]
        save('extractor_repeatability.json',{j[0]:f.result() for j,f in zip(jobs,fs)})
