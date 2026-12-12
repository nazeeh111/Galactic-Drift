"""Label-masked, paired timing challenges. The truth key is separate from scoring.

For the original run use 'seal', commit the digest, then generate masked
predictions with 'prepare' and 'predict'. Only 'open' reads both predictions
and the assignments. 'replay' uses the now-public key on a clean checkout.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import secrets
import numpy as np
from catalog import WORK,read,write
from field import (Panel,DESIGN,OBS,SIM,IDS,PAIRS,MEMBER,Q0,vec)

KEY=WORK/'blind.key'
SEAL=DESIGN/'blind.sha256'
PUBLIC=SIM/'disclosed-seed.txt'
PRED=SIM/'masked_estimates.csv'
CASES=['blank','clock','drift_clock','amplified','opposite','intrinsic','companion_spot','sky_only']
def digest(b): return hashlib.sha256(b).hexdigest()


def seal():
    if SEAL.exists() or KEY.exists(): raise ValueError("challenge already sealed")
    key=secrets.token_bytes(32).hex().encode('ascii')+b'\n'
    KEY.write_bytes(key)
    SEAL.write_text(digest(key)+'\n')


def mapping(key):
    if digest(key)!=SEAL.read_text().strip(): raise ValueError('key commitment mismatch')
    order=CASES.copy()
    # Sort by keyed hash to avoid dependence on random generator versions.
    order.sort(key=lambda c: hashlib.sha256(key+c.encode()).digest())
    sign=1 if hashlib.sha256(key+b'sign').digest()[0]&1 else -1
    return {f'case{i+1:02d}':c for i,c in enumerate(order)},sign


def clock_vector(p):
    # Offsets + a mission-specific linear drift + sky dipole per window.
    idx=np.unique(p.window,return_inverse=True)[1]
    tess=p.mission=='T'
    offset=3.8*tess+.47*np.sin(1.91*idx)
    linear=.001*(p.t-1.)*3652.5*tess
    sky=1.5*np.sin(.31*idx)*(p.dir[:,0]+.4*p.dir[:,2])
    return offset+linear,sky


def challenges(p,key):
    labels,sign=mapping(key)
    clock,sky=clock_vector(p)
    # Long-period light time plus opposite-sign changes in eclipse shape.
    phi=np.array([int(hashlib.sha256(key+k.encode()).hexdigest()[:6],16)/2**24 for k in p.id])
    anti=np.where(p.kind=='P',1.,-1.)
    companion=25*np.sin(2*np.pi*(p.t/4.+phi))
    spot=7*anti*np.cos(2*np.pi*(p.t/.17+phi))
    # Column-space equality, implemented independently of the Galactic vector.
    intrinsic=sum(p.extra[:,j]*p.stars[k]['gal'] for j,k in enumerate(np.unique(p.id)))
    inc={'blank':np.zeros_like(p.x),'clock':clock,'drift_clock':clock+sign*p.x,
         'amplified':clock+sky+sign*p.x*10000.,'opposite':anti*p.x*10000.,
         'intrinsic':clock+sign*intrinsic,'companion_spot':clock+sky+companion+spot,'sky_only':sky}
    return {tag:p.y+inc[case] for tag,case in labels.items()}


def prepare(panel,key,folder):
    folder.mkdir(parents=True,exist_ok=True)
    blinded=challenges(panel,key)
    write(folder/'challenge.csv',[dict(index=i,**{tag:y[i] for tag,y in blinded.items()})
                                   for i in range(len(panel.y))])


def predict(panel,folder,out):
    # No KEY or assignment function is used in this stage.
    items=read(folder/'challenge.csv')
    if [int(r['index']) for r in items]!=list(range(len(panel.y))):
        raise ValueError("blind row/order mismatch")
    estimators={m:panel.solve(m) for m in ('ephemeris','trend','sky')}
    estimators['paired']=panel.difference('trend')
    rows=[]
    for tag in sorted(set(items[0])-{'index'}):
        y=vec(items,tag)
        for mode,est in estimators.items():
            h=est['h']
            rows.append(dict(tag=tag,mode=mode,scale=h@y,
                             delta=h@(y-panel.y),white_se=est['se']))
    write(out,rows)


def unseal(key,pred,path):
    labels,sign=mapping(key)
    rows=[]
    for r in read(pred):
        name=labels[r['tag']]
        amp={'blank':0,'clock':0,'drift_clock':sign,'amplified':10000*sign,
             'intrinsic':0,'companion_spot':0,'opposite':0,'sky_only':0}[name]
        if r['mode']=='sky' and name in ('clock','blank','drift_clock','amplified','sky_only','intrinsic'):
            target=sign if name=='intrinsic' else amp
            if abs(float(r['delta'])-target)>1.e-5:
                raise AssertionError((name,target,r['delta']))
        rows.append({**r,'case':name,'galactic_scale_injected':amp})
    write(path,rows)
    return rows


def main(action):
    folder=WORK/'masked'
    if action=='seal': return seal()
    p=Panel(read(OBS/'matched.csv'))
    if action=='prepare': prepare(p,KEY.read_bytes(),folder)
    elif action=='predict': predict(p,folder,PRED)
    elif action=='open':
        key=KEY.read_bytes()
        records=unseal(key,PRED,SIM/'recovery.csv')
        PUBLIC.write_bytes(key)
        print([(r['case'],r['delta']) for r in records if r['mode']=='sky'])
    elif action=='replay':
        folder=WORK/'replay'
        key=PUBLIC.read_bytes()
        prepare(p,key,folder)
        pred=folder/'predictions.csv'
        predict(p,folder,pred)
        test=unseal(key,pred,folder/'recovery.csv')
        actual=read(SIM/'recovery.csv')
        if len(test)!=len(actual) or len(test)!=len(CASES)*4: raise AssertionError('case count')
        for row,ref in zip(test,actual):
            if any(str(row[k])!=ref[k] for k in ('case','tag','mode','galactic_scale_injected')):
                raise AssertionError('mapping drift')
            np.testing.assert_allclose([float(row[k]) for k in ('scale','delta','white_se')],
                [float(ref[k]) for k in ('scale','delta','white_se')],rtol=1.e-6,atol=2.e-5)
        print('PASS',len(test),'masked estimates')
        print({r['case']:float(r['delta']) for r in test if r['mode']=='sky'})
    else: raise ValueError('unknown stage')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['seal','prepare','predict','open','replay'])
    main(parser.parse_args().action)
