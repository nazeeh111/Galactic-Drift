"""Match published eclipses using absolute dates. Cycle labels differ for secondaries.

Reference windows are the nonmissing numerical entries of Welsh et al. (2012),
arXiv 1204.3955, supplementary tables 6 & 7. No original flux files needed.
"""
from pathlib import Path
import argparse
import numpy as np
from catalog import ROOT, WORK, read, write
from field import OBS, OUT, vec
from physical import DAY
from timing import mad


def compare(field):
    control=read(OBS/'kepler34.csv')
    src=read(field)
    events={}
    for k,rows,tc in [('8572936',control,'bkjd_calc'),('9837578',src,'bkjd')]:
        for kind in 'PS':
            s=[r for r in rows if r['kic']==k and r['kind']==kind and float(r[tc])<900.]
            events[k,kind]=s,vec(s,tc)
    ref=read(WORK/'welsh.csv')
    if len(ref)!=102: raise ValueError("unexpected Welsh table length")
    pairs=[]
    for v in ref:
        k,kind=v['kic'],v['kind']
        pub=float(v['bkjd_pub'])
        selection,times=events[k,kind]
        match=np.flatnonzero(abs(times-pub)<.05)
        if not len(match): continue
        if len(match)!=1: raise ValueError("ambiguous time")
        j=match[0]
        rec=selection[j]
        dr=(times[j]-pub)*DAY
        pairs.append(dict(kic=k,kind=kind,cycle=rec['cycle'],published_error_s=v['sigma_s'],
              a_minus_pub_s=dr+float(rec['a_s']),b_minus_pub_s=dr+float(rec['b_s'])))
    if len(set((v['kic'],v['kind'],v['cycle']) for v in pairs))!=len(pairs):
        raise ValueError('reuse of published time')
    write(OBS/'welsh_comparison.csv',pairs)
    summary(pairs)


def summary(pairs):
    out=[]
    for k in ['8572936','9837578']:
        for kind in 'PS':
            for method in 'ab':
                sub=[r for r in pairs if r['kic']==k and r['kind']==kind]
                delta=vec(sub,method+'_minus_pub_s')
                out.append(dict(kic=k,kind=kind,method=method,n=len(delta),
                       published_sigma_median_s=np.median(vec(sub,'published_error_s')),
                       median_difference_s=np.median(delta),mad_s=mad(delta),
                       median_if_old_utc_s=np.median(delta)-66.184))
    write(OUT/'external.csv',out)
    print('Welsh matches',len(pairs),'median raw offsets and MAD')
    for r in out: print(r['kic'],r['kind'],r['method'],r['n'],round(r['median_difference_s'],3),round(r['mad_s'],3))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--field',default=OBS/'times.csv',type=Path)
    args=parser.parse_args()
    if args.reference: compare(args.field)
    else: summary(read(OBS/'welsh_comparison.csv'))
