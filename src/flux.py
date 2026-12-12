"""Masked time shifts in exposure-integrated photometry, independently refitted.

This challenge tests transfer through both estimators. It does not remove the
original noise or orbital evolution. The interpolation kernel is independent
of the spline template used to time the events.
"""
import argparse
import hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
from catalog import ROOT, WORK, write, read
from field import GAIA, SIM, BASE, DAY, DECADE, Q0, fit, nuisance
from physical import Galactic
from photometry import kepler
from timing import segments, coverage, KEP_LC, template, estimate, background
from extract import metadata
from pilot import EP, P
from blind import KEY, PUBLIC, SEAL, digest

RED=ROOT/'data/observations/flux_windows.csv'
PRED=SIM/'flux_masked.csv'
NAMES=['clock','cosmic','nothing','accelerated','spots']
COORDS={'6131659':(74.7165,9.7685),'8572936':(78.3387,9.8902)}


def export():
    """Save only the reduced windows in local continuum and duration units."""
    rows=[]
    for key in COORDS:
        if key=='8572936':
            t,y,e=np.loadtxt(WORK/'kepler34.csv',delimiter=',').T
        else: t,y,e=kepler(key)
        for label in 'PS':
            if key=='8572936':
                ep=EP+(label=='S')*.6207*P
                p=P
                dur=.24 if label=='P' else .54
            else: ep,p,dur,_,_=metadata(key,label)
            for n,tc,d in segments(t,y,e,ep,p,dur,KEP_LC):
                if not coverage(d,KEP_LC/dur): continue
                x,f,err=d
                base=background(x,f)
                if not base: continue
                for xi,res,ei in zip(x,base[0],err):
                    rows.append(dict(kic=key,kind=label,cycle=n,bkjd=round(tc,9),
                         duration=round(dur,10),phase_width=round(xi,11),
                         residual_ppm=round(res*1.e6,4),error_ppm=round(ei*1.e6,4)))
    write(RED,rows)


def assignment(key):
    if digest(key)!=SEAL.read_text().strip(): raise ValueError("commitment")
    def tag(s): return hashlib.sha256(b'flux'+key+s.encode()).digest()
    return dict(zip(['f1','f2','f3','f4','f5'],sorted(NAMES,key=tag))),(-1 if tag('sign')[0]<128 else 1)


def inputs():
    groups={}
    for r in read(RED):
        k=(r['kic'],r['kind'],int(r['cycle']),float(r['bkjd']),float(r['duration']))
        groups.setdefault(k,[]).append((float(r['phase_width']),1.+float(r['residual_ppm'])*1.e-6,
                                      float(r['error_ppm'])*1.e-6))
    return {k:tuple(np.array(g).T) for k,g in groups.items()}


def field(star):
    # Design distances for controls only. 6131659 has a poor astrometric solution.
    return sum(Galactic(*COORDS[star],1./float(GAIA[star]['parallax'])))


def prepare(key,folder):
    tags,sign=assignment(key)
    split={}
    for (star,label,n,tc,dur),(x,f,s) in inputs().items():
        t=(tc-BASE)*DAY/DECADE
        cosmic=sign*field(star)*Q0*t*t
        clock=3.8*(tc>=900.)
        delta={'clock':clock,'cosmic':clock+cosmic,'nothing':0.,'accelerated':clock+10000*cosmic,
               'spots':clock}
        kernel=PchipInterpolator(x,f)
        for tag,case in tags.items():
            # Shift the integrated samples. No deconvolution or extrapolation.
            xx=np.clip(x-delta[case]/(dur*DAY),x.min(),x.max())
            flux=f+kernel(xx)-kernel(x)
            if case=='spots':
                flux+=.003*np.ptp(f)*(1 if label=='P' else -1)*np.sin(tc/31)*np.exp(-((x-.21)/.08)**2)
            split.setdefault(tag,[]).extend(flux)
    folder.mkdir(exist_ok=True,parents=True)
    for tag,flux in split.items(): np.save(folder/(tag+'.npy'),flux,allow_pickle=False)


def predict(folder,out):
    data=inputs()
    templates={}
    for star in COORDS:
        for kind in 'PS':
            training=[(d,k[4]) for k,d in data.items() if k[0]==star and k[1]==kind and k[3]<500]
            templates[star,kind]=template([v[0] for v in training],KEP_LC/training[0][1])
    masked={p.stem:np.load(p,allow_pickle=False) for p in sorted(folder.glob('f[1-5].npy'))}
    if len(masked)!=5: raise ValueError('incomplete mask')
    at=0; events=[]; drop=0
    for (star,kind,cycle,tc,dur),(x,f,s) in data.items():
        obs={tag:flux[at:at+len(x)] for tag,flux in masked.items()}
        at+=len(x)
        try:
            rr={tag:estimate((x,flux,s),templates[star,kind],dur) for tag,flux in
                {'base':f,**obs}.items()}
        except ValueError:
            drop+=1
            continue
        events.append((star,kind,tc,rr))
    if any(at!=len(v) for v in masked.values()): raise ValueError('row drift')
    stars=np.array([e[0] for e in events])
    kinds=np.array([e[1] for e in events])
    tc=np.array([e[2] for e in events])
    t=(tc-BASE)*DAY/DECADE
    x=Q0*t**2*np.array([field(k) for k in stars])
    z=nuisance(t,stars,kind=kinds,extra=(tc>=900)[:,None])
    rows=[]
    for m in 'ab':
        se=np.array([e[3]['base']['s'+m+'_s'] for e in events])
        y=np.array([e[3]['base'][m+'_s'] for e in events])
        baseline=fit(x,y,z,se)
        h=baseline['h']
        for tag in masked:
            a=np.array([e[3][tag][m+'_s'] for e in events])
            rows.append(dict(tag=tag,method=m,n=len(a),lost=drop,scale=h@a,
                             paired_delta=h@(a-y),white_sigma=baseline['se'],
                             change_rms_s=np.sqrt(np.mean((a-y)**2))))
    write(out,rows)


def score(key,path,out):
    tags,sign=assignment(key)
    pred=read(path)
    for r in pred:
        case=tags[r['tag']]
        r['case']=case
        r['truth']=sign*(1 if case=='cosmic' else (10000 if case=='accelerated' else 0))
        ref=next(c for c in pred if c['method']==r['method'] and tags[c['tag']]=='clock')
        r['relative_to_clock']=float(r['paired_delta'])-float(ref['paired_delta'])
    write(out,pred)
    print([(r['method'],r['case'],round(float(r['paired_delta']),4),
            round(r['relative_to_clock'],4),r['truth']) for r in pred])


def main(step):
    folder=WORK/'flux_blind'
    if step=='export': export()
    elif step=='prepare': prepare(KEY.read_bytes(),folder)
    elif step=='predict': predict(folder,PRED)
    elif step=='open': score(PUBLIC.read_bytes(),PRED,SIM/'flux_recovery.csv')
    elif step=='replay':
        folder=WORK/'flux_replay'
        key=PUBLIC.read_bytes()
        prepare(key,folder)
        predict(folder,folder/'fitted.csv')
        score(key,folder/'fitted.csv',folder/'scores.csv')
        for a,b in zip(read(folder/'scores.csv'),read(SIM/'flux_recovery.csv'),strict=True):
            for name in ('tag','method','case','n','lost','truth'): assert a[name]==b[name]
            for name in ('paired_delta','scale','relative_to_clock'):
                np.testing.assert_allclose(float(a[name]),float(b[name]),rtol=1.e-4,atol=.01)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['export','prepare','predict','open','replay'])
    main(parser.parse_args().step)
