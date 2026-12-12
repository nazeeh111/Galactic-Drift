"""Supplementary masked control using actual integrated data with translated timestamps.

The original photometric challenge perturbs flux at fixed timestamps. A clock
instead changes the assigned times. This experiment changes only those times.
The same constant delay applies to a complete eclipse (no change in sampling).
"""
import argparse
import hashlib
import numpy as np
from flux import inputs,field,COORDS
from field import Q0,BASE,DAY,DECADE,nuisance,fit,SIM
from catalog import WORK,read,write
from timing import KEP_LC,estimate,template

LOCK=SIM/'timewarp.sha256'
KEY=WORK/'timewarp.seed'
DISCLOSED=SIM/'timewarp-seed.txt'
PRED=SIM/'timewarp_masked.csv'


def labels(seed):
    if hashlib.sha256(seed).hexdigest()!=LOCK.read_text().strip():
        raise ValueError('seed changed')
    def scramble(z): return hashlib.sha256(seed+z.encode()).digest()
    names=['clock','drift_clock','blank','strong']
    sign=1 if scramble('direction')[0]<128 else -1
    return dict(zip(['w1','w2','w3','w4'],sorted(names,key=scramble))),sign


def make(seed,path):
    key,sgn=labels(seed)
    path.mkdir(parents=True,exist_ok=True)
    obs=inputs()
    for tag,which in key.items():
        times=[]
        for (k,kind,n,tc,dur),(x,y,e) in obs.items():
            clock=3.8*(tc>=900.)
            a=sgn*field(k)*Q0*((tc-BASE)*DAY/DECADE)**2
            dt={'blank':0.,'clock':clock,'drift_clock':clock+a,'strong':clock+10000*a}[which]
            times.extend(x+dt/DAY/dur)
        np.save(path/(tag+'.npy'),times,allow_pickle=False)


def predict(folder,path):
    cases={p.stem:np.load(p,allow_pickle=False) for p in sorted(folder.glob('w[1-4].npy'))}
    assert len(cases)==4
    data=inputs()
    models={}
    for k in COORDS:
        for kind in 'PS':
            seq=[(key[4],d) for key,d in data.items() if key[0]==k and key[1]==kind and key[3]<500]
            models[k,kind]=template([s[1] for s in seq],KEP_LC/seq[0][0])
    at=0; measures=[]
    for (k,kind,n,tc,dur),(x,y,e) in data.items():
        variants={'base':x,**{tag:xx[at:at+len(x)] for tag,xx in cases.items()}}
        at+=len(x)
        trial={}
        try:
            for mode in ('fixed','local'):
                for tag,u in variants.items():
                    # Recenter at the sampling midpoint, using no information
                    # about the injected delay, then translate the estimate back.
                    center=(u[0]+u[-1])/2 if mode=='local' else 0.
                    r=estimate((u-center,y,e),models[k,kind],dur)
                    for m in 'ab': r[m+'_s']+=center*DAY*dur
                    trial[mode,tag]=r
        except ValueError: continue
        measures.append((k,kind,tc,trial))
    assert all(len(x)==at for x in cases.values())
    t=np.array([m[2] for m in measures])
    k=np.array([m[0] for m in measures])
    typ=np.array([m[1] for m in measures])
    u=(t-BASE)*DAY/DECADE
    z=nuisance(u,k,kind=typ,extra=(t>=900)[:,None])
    x=Q0*u*u*np.array([field(i) for i in k])
    out=[]
    for mode in ('fixed','local'):
        for m in 'ab':
            baseline=np.array([q[3][mode,'base'][m+'_s'] for q in measures])
            err=np.array([q[3][mode,'base']['s'+m+'_s'] for q in measures])
            r=fit(x,baseline,z,err)
            for tag in sorted(cases):
                shifted=np.array([q[3][mode,tag][m+'_s'] for q in measures])
                out.append(dict(mode=mode,method=m,tag=tag,kept=len(t),delta=r['h']@(shifted-baseline),
                                white_sigma=r['se'],absolute=r['h']@shifted))
    write(path,out)


def score(seed,masked,path):
    key,sgn=labels(seed)
    rows=read(masked)
    for r in rows:
        name=key[r['tag']]
        truth=sgn*{'blank':0,'clock':0,'drift_clock':1,'strong':10000}[name]
        r.update(case=name,truth=truth,error=float(r['delta'])-truth)
    write(path,rows)
    print('Translated timestamps',[(r['mode'],r['method'],r['case'],round(float(r['delta']),5)) for r in rows])


def main(step):
    folder=WORK/'warp'
    if step=='prepare': make(KEY.read_bytes(),folder)
    elif step=='predict': predict(folder,PRED)
    elif step=='open':
        seed=KEY.read_bytes()
        score(seed,PRED,SIM/'timewarp.csv')
        DISCLOSED.write_bytes(seed)
    elif step=='replay':
        seed=DISCLOSED.read_bytes()
        folder=WORK/'warp_replay'
        make(seed,folder)
        predict(folder,folder/'masked.csv')
        score(seed,folder/'masked.csv',folder/'scores.csv')
        for a,b in zip(read(folder/'scores.csv'),read(SIM/'timewarp.csv'),strict=True):
            for k in ('mode','method','case','tag','kept','truth'): assert a[k]==b[k]
            np.testing.assert_allclose(float(a['delta']),float(b['delta']),rtol=2.e-5,atol=.02)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['prepare','predict','open','replay'])
    main(parser.parse_args().step)
