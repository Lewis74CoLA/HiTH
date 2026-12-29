"""Serial restartable train/predict/score jobs from a TSV manifest."""
import csv, fcntl, hashlib, json, subprocess, sys
from pathlib import Path

def digest(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def run(row):
    cmd=[sys.executable,'-m',('hith.workflow' if row.get('mode')=='counts' else 'hith'),row['command'],row['input']]
    dst=Path(row['output'])
    dst.parent.mkdir(exist_ok=True,parents=True)
    stamp=dst.with_name(dst.name+'.json')
    inputs=[row['input']]
    options=[]
    for k in ['checkpoint','config','seed','arm']:
        if row.get(k):
            options.extend(['--'+k,row[k]])
            if k not in ('seed','arm'):
                inputs.append(row[k])
    with open(str(dst)+'.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        spec=[row,[digest(f) for f in inputs]]
        if dst.exists() and stamp.exists() and json.loads(stamp.read_text())==[spec,digest(dst)]:
            return
        temp=dst.with_name(dst.name+'.next')
        if temp.exists() or (dst.exists() and not stamp.exists()):
            raise FileExistsError('Inspect untracked output '+str(dst))
        subprocess.run(cmd+[str(temp)]+options,check=True)
        receipt=stamp.with_suffix('.tmp')
        receipt.write_text(json.dumps([spec,digest(temp)]))
        receipt.replace(stamp)
        temp.replace(dst)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", help="TSV job manifest")
    with open(parser.parse_args().jobs) as stream:
        for job in csv.DictReader(stream,delimiter='\t'):
            run(job)
