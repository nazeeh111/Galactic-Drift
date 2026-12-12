"""Post-lock diagnostics on the development targets and re-extracted Kepler times."""
from collections import defaultdict,Counter
import numpy as np
from field import OBS,OUT,BASE,DAY,DECADE,Q0,fit,nuisance
from catalog import read,write
from photometry import kepler,tess_tables,coverage_index,tess,PROVIDERS
from timing import KEP_LC,template,segments,coverage,estimate,mad
from extract import aggregate,metadata
from pilot import EP,P


def controls():
    rows=[]; rejection=[]
    for k in ('6131659','8572936'):
        windows=coverage_index(tess_tables(k))
        chosen={}
        for (i,name,ex),(n,a,b) in windows.items():
            score=(ex,PROVIDERS.index(name),-n)
            if b-a<3: continue
            if i not in chosen or score<chosen[i][0]:
                chosen[i]=(score,dict(near=k,far='',provider=name,exposure_s=ex,
                              btjd_start=a,btjd_end=b,window=f'T{i:03d}',split='control'))
        plan=[e[1] for e in chosen.values()]
        obs=tess(k,plan,reveal=True)
        kt,kf,ke=kepler(k)
        for kind in 'PS':
            if k=='6131659':ep,p,w,*_=metadata(k,kind)
            else:ep,p,w=EP+(kind=='S')*.6207*P,P,.24 if kind=='P' else .54
            kk=list(segments(kt,kf,ke,ep,p,w,KEP_LC))
            train=[d for n,tc,d in kk if tc<700 and coverage(d,KEP_LC/w)]
            tmpl={}
            for window,series in [('K',(kt,kf,ke,KEP_LC,'KEB-dtr'))]+sorted(obs.items()):
                t,y,e,exp,prov=series
                if exp not in tmpl: tmpl[exp]=template(train,KEP_LC/w,output_exposure=exp/w)
                for cycle,tc,d in segments(t,y,e,ep,p,w,exp):
                    common=dict(kic=k,kind=kind,cycle=cycle,bkjd=tc,provider=prov,window=window)
                    try:
                        if not coverage(d,exp/w): raise ValueError('coverage')
                        r=estimate(d,tmpl[exp],w)
                    except ValueError as exc:
                        rejection.append(dict(**common,why=str(exc)))
                        continue
                    rows.append(dict(**common,exposure_s=exp*DAY,**r))
    write(OBS/'controls.csv',rows)
    if rejection: write(OBS/'control_exclusions.csv',rejection)
    print('validation sample',Counter((r['kic'],r['kind'],r['window'][0]) for r in rows))
    compare_controls()


def compare_controls():
    rows=read(OBS/'controls.csv')
    a=read(OBS/'kepler34.csv')
    lookup={(r['kind'],r['cycle']):r for r in a}
    results=[]
    for kind in 'PS':
        for method in 'ab':
            diff=[]
            for r in rows:
                if r['window']!='K' or r['kic']!='8572936' or r['kind']!=kind: continue
                ref=lookup.get((kind,r['cycle']))
                if ref: diff.append(float(r[method+'_s'])-float(ref[method+'_s']))
            results.append(dict(kind=kind,method=method,n=len(diff),median_s=np.median(diff),mad_s=mad(np.array(diff))))
    write(OUT/'reduction_comparison.csv',results)
    check=[]
    for k in ('6131659','8572936'):
        for kind in 'PS':
            for method in 'ab':
                pp=[r for r in rows if r['kic']==k and r['kind']==kind]
                tt=np.array([float(r['bkjd']) for r in pp])
                x=(tt-BASE)/365.25
                z=np.column_stack([np.ones(len(x)),x])
                y=np.array([float(r[method+'_s']) for r in pp])
                sel=np.array([r['window']=='K' for r in pp])
                b=np.linalg.lstsq(z[sel],y[sel],rcond=None)[0]
                delta=y-z@b
                if not np.any(~sel): continue
                check.append(dict(kic=k,kind=kind,method=method,nK=int(sel.sum()),nT=int((~sel).sum()),
                      kepler_mad_s=mad(delta[sel]),tess_offset_s=np.median(delta[~sel]),tess_mad_s=mad(delta[~sel])))
    write(OUT/'controls_extrapolation.csv',check)


if __name__=='__main__': controls()
