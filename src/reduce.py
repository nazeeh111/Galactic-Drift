"""Checkpoint the expensive event fits by star and input fingerprint."""
import os
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import hashlib
import io
from pathlib import Path
from catalog import ROOT,CAT,WORK,read,write
from extract import events,aggregate,ephemerides
from photometry import names,coverage_index,tess_tables,PROVIDERS,DESIGN
from field import IDS,PAIRS,OBS,shared_rows
from tables import sha


def fingerprint(k,rows,mode):
    h=hashlib.sha256((k+mode+str(sorted(tuple(sorted(r.items())) for r in rows))).encode())
    paths=[ROOT/'src'/n for n in ['timing.py','extract.py','photometry.py','tables.py','reduce.py']]
    for path in paths+[CAT,names(k)[0][0]]+([names(k)[1][0]] if rows else []):
        h.update(sha(path).encode())
    return h.hexdigest()


def fit_one(item):
    k,plan,mode=item
    rows=[r for r in plan if k in (r['near'],r['far'])]
    reveal=mode in ('full','corr')
    requested=[r for r in rows if (reveal or r['split']!='test')]
    checkpoint=WORK/'epochs'/fingerprint(k,requested,mode)
    if (checkpoint/'complete').exists():
        return read(checkpoint/'accepted.csv'),read(checkpoint/'dropped.csv')
    a,b=events(k,requested,reveal,'corr' if mode=='corr' else 'dtr')
    write(checkpoint/'accepted.csv',a)
    if b: write(checkpoint/'dropped.csv',b)
    else: (checkpoint/'dropped.csv').write_text('kic,kind,cycle,window,reason\n')
    (checkpoint/'complete').write_text(k+'\n')
    return read(checkpoint/'accepted.csv'),read(checkpoint/'dropped.csv')


def run(mode,jobs=2,subset=None):
    plan=read(DESIGN/'tess_windows.csv')
    keys=IDS if subset is None else subset
    todo=[(k,plan,mode) for k in keys]
    out=OBS if mode=='full' else WORK/mode
    samples=[]; losses=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for a,b in pool.map(fit_one,todo):
            samples.extend(a); losses.extend(b)
    if len({(r['kic'],r['kind'],r['cycle']) for r in samples})!=len(samples):
        raise ValueError('duplicate events')
    if subset: return
    windows=aggregate(samples)
    common=shared_rows(windows)
    write(out/'times.csv',samples)
    write(out/'rejects.csv',losses)
    write(out/'windows.csv',windows)
    write(out/'matched.csv',common)
    print('events',len(samples),'rejected',len(losses),'bins',len(windows),'shared',len(common))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['train','full','corr'])
    ap.add_argument('--jobs',type=int,default=2)
    ap.add_argument('--keys',nargs='+')
    a=ap.parse_args()
    run(a.mode,a.jobs,a.keys)
