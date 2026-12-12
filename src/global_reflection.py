"""Post hoc global reflection timings using fixed windows and local coordinates.

Apply every linear-interpolation segment exactly rather than relying on
the unimodality of the original reflection search. This never modifies
the blind predictions or the primary catalog.
"""
import argparse
import numpy as np
from collections import defaultdict
from catalog import ROOT,read,write
from field import IDS,DESIGN,OBS,OUT,DAY,Panel,vec
from timing import background,segments,KEP_LC,reflect
from photometry import kepler,tess
from extract import metadata
from local_clock import local_coordinate,aggregate
from reflection_audit import exact

TIMES=ROOT/'data/exploratory/global_reflection.csv'


def solve(t,y,e,duration):
    u,c=local_coordinate(t)
    x=u/duration
    bg=background(x,y)
    if bg is None: raise ValueError("baseline")
    adjusted,sigma=bg
    index=abs(x)<.66
    if min(sum(index&(x<0)),sum(index&(x>0)))<3: raise ValueError('wing')
    if np.max(np.diff(x[index]))>max(.18,2.3*np.median(np.diff(x))): raise ValueError('gap')
    shift,cost,fun=exact(x,y)
    if abs(shift)>.16: raise ValueError('edge')
    # A local slope error, comparable with the original B formal errors.
    def reflect_error(d):
        return adjusted[index]-np.interp(2*d-x[index],x,adjusted)
    grad=(reflect_error(shift+1.e-5)-reflect_error(shift-1.e-5))/(2.e-5)
    if np.linalg.norm(grad)<1.e-9: raise ValueError('flat')
    s=max(np.sqrt(cost/max(1,sum(index)-1)),np.sqrt(2)*max(sigma,np.median(e)))
    err=duration*np.sqrt(2)*s/np.linalg.norm(grad)
    try:
        local=reflect(x,y,e)[0]
        local_diff=(local-shift)*duration
        gap=fun(local)-cost
        if gap< -1.e-8: raise AssertionError(('global objective above local',gap))
    except ValueError:
        local_diff='';gap=''
    return duration*shift+c,err,local_diff,gap


def compute():
    plan=read(DESIGN/'tess_windows.csv')
    source=read(OBS/'times.csv')
    records=[]
    for k in IDS:
        rows=[r for r in source if r['kic']==k]
        tab={(r['window'] if r['window'][0]=='T' else 'K',r['kind'],int(r['cycle'])):r for r in rows}
        curves={'K':(*kepler(k),KEP_LC,'KEB')}
        curves.update(tess(k,plan,True))
        count=0
        for win,(t,y,s,exp,_) in curves.items():
            for kind in 'PS':
                ep,p,w,*_=metadata(k,kind)
                for cycle,tc,(x,f,e) in segments(t,y,s,ep,p,w,exp):
                    if (win,kind,cycle) not in tab: continue
                    r=tab[win,kind,cycle]
                    q={key:r[key] for key in ('kic','kind','cycle','window','bkjd')}
                    try:
                        t0,err,delta,gap=solve(x*w*DAY,f,e,w*DAY)
                        flag='ok'
                    except ValueError as exc:
                        if str(exc) not in ('wing','gap','edge','flat','baseline'):raise
                        flag=str(exc);t0=err=delta=gap=''
                    records.append(dict(**q,b_s=t0,sb_s=err,local_minus_global_s=delta,
                                    local_excess_loss=gap,flag=flag))
                    count+=1
        if count!=len(rows): raise ValueError('event count')
        print(k,count,flush=True)
    write(TIMES,records)


def summarize():
    base=read(OBS/'times.csv')
    index=lambda r:(r['kic'],r['kind'],r['cycle'],r['window'])
    lookup={index(r):r for r in base}
    best=read(TIMES)
    if not len(lookup)==len(best)==len(set(index(r) for r in best)):
        raise ValueError('duplicate or missing')
    valid=[r for r in best if r['flag']=='ok' and r['local_minus_global_s']!='']
    print('joint usable',len(valid),'absolute local-global >1s',sum(abs(vec(valid,'local_minus_global_s'))>1.))
    output=[]
    for name in ('catalog','local','global'):
        rows=[]
        for r in valid:
            p=lookup[index(r)]
            b={'catalog':float(p['b_s']),'global':float(r['b_s']),
               'local':float(r['b_s'])+float(r['local_minus_global_s'])}[name]
            # Common original event error proxies. Recompute affine-invariant
            # empirical window scatter for each timing alternative.
            rows.append({**p,'b_s':b})
        bins=aggregate(rows)
        m=Panel(bins,method='b').solve()
        output.append(dict(method=name,n=len(rows),matched_bins=len(bins),scale=m['theta'],
                           formal_se=m['se'],chi2=m['chi2'],dof=m['dof']))
    write(OUT/'reflection_comparison.csv',output)
    for row in output: print(row)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild',action='store_true')
    if parser.parse_args().rebuild: compute()
    summarize()
