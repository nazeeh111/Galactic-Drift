"""Why a physical flux delay and a clock translation have different responses.

This post-disclosure check measures the distance to a reflection knot and an
independent, within-segment prediction at the actual sampled fluxes. No new
light curves or rescoring of the discovery sample are involved.
"""
import numpy as np
import argparse
from catalog import read,write
from field import IDS,DAY,OBS,SIM,vec,DESIGN
from timing import background,segments
from photometry import tess
from extract import metadata
from global_reflection import TIMES as GLOBAL
from local_clock import REFERENCE,local_coordinate,aggregate
from forward import MODELS,identity,flux_delta,NODES
from forward_audit import EXACT,DETAIL,influence,event_weight

CHECK=SIM/'reflection_transfer.csv'
SUMMARY=SIM/'reflection_groups.csv'


def branch(u,flux,pert,shift,width):
    """Nearest knot and exact optimum for perturbed flux on this one segment.

    At a fixed membership d*=(t_i+t_j)/2 is a change in interpolation slope.
    At d, the residual derivative on one segment is -2m_i. A constrained
    least-squares step tests the shifted solution without a second global search.
    """
    a=u[np.abs(u)<.66*width]
    xi=2*shift-a
    index=np.searchsorted(u,xi,side='right')
    left=np.r_[-np.inf,u][index]
    right=np.r_[u,np.inf][index]
    lo=np.max((left+a)/2.)
    hi=np.min((right+a)/2.)
    nearest=min(abs(shift-lo),abs(hi-shift))
    f=background(u/width,flux+pert)[0]
    residual=f[np.abs(u)<.66*width]-np.interp(xi,u,f)
    m=np.r_[0.,np.diff(f)/np.diff(u),0.][index]
    if m@m<=0.:raise ValueError('constant profile')
    delta=(m@residual)/(2*(m@m))
    return nearest,np.clip(shift+delta,lo,hi)-shift


def compute():
    baseline={identity(r):r for r in read(GLOBAL) if r['flag']=='ok'}
    truth={identity(r):r for r in read(DETAIL)}
    injected={identity(r):r for r in read(EXACT) if r['flag']=='ok'}
    real={identity(r):r for r in read(OBS/'times.csv')}
    common=[r for r in read(REFERENCE) if identity(r) in baseline and identity(r) in injected]
    group=aggregate([dict(r,b_s=baseline[identity(r)]['b_s'],sb_s=baseline[identity(r)]['sb_s']) for r in common])
    weights=influence(group,'b')
    ww=read(DESIGN/'tess_windows.csv')
    out=[]
    for k in IDS:
        models={r['kind']:{s:float(r[s]) for s in ('width','radius_ratio','impact_fraction','normalization')}
                for r in read(MODELS) if r['kic']==k}
        rows={(r['kind'],int(r['cycle']),r['window']):r for r in common
              if r['kic']==k and r['window'].startswith('T') and event_weight(r,weights)}
        for label,(t,y,s,exp,provider) in tess(k,ww,True).items():
            for kind in 'PS':
                ep,p,w,*_=metadata(k,kind)
                for cyc,tc,(x,f,e) in segments(t,y,s,ep,p,w,exp):
                    q=rows.get((kind,cyc,label))
                    if q is None:continue
                    key=identity(q);detail=truth[key]
                    original=float(baseline[key]['b_s'])
                    field=float(detail['expected_s'])
                    step=float(detail['clock_s'])
                    shifted=float(injected[key]['b_s'])-step-original
                    u,c=local_coordinate(x*w*DAY)
                    x0=x-float(q['a_s'])/(w*DAY)
                    grid=x0[:,None]+exp*NODES[None,:]/(2.*w)
                    delt=flux_delta(grid,models[kind],field/(w*DAY),float(real[key]['depth']))
                    distance,change=branch(u,f,delt,original-c,w*DAY)
                    h=event_weight(q,weights)
                    out.append(dict(kic=k,kind=kind,cycle=cyc,window=label,exposure_s=round(exp*DAY,5),
                            nearest_knot_s=distance,physical_s=field,observed_s=shifted,
                            branch_prediction_s=change,within_branch=int(abs(shifted-change)<1.e-6),
                            efficiency=shifted/field,weight=h,expected=h*field,error=h*(shifted-field)))
    if len(out)!=1183 or len(set(identity(r) for r in out))!=1183:raise ValueError('failed event join')
    write(CHECK,out)


def summarize():
    r=read(CHECK)
    loss=vec(r,'error')
    rr=vec(r,'efficiency')
    pinned=vec(r,'nearest_knot_s')<1.e-6
    iii=vec(r,'within_branch')>0.
    groups={'all':np.ones(len(r),bool),'knot':pinned,'interior':~pinned,'below_0.1':abs(rr)<.10,
            'branch_correct':iii,'interior_correct':iii&~pinned,'interior_missed':~iii&~pinned}
    for key in ('kic','exposure_s'):
        for val in sorted(set(row[key] for row in r)):groups[key+'_'+val]=np.array([q[key]==val for q in r])
    summary=[]
    for name,idx in groups.items():
        if not sum(idx):continue
        item=dict(group=name,n=int(sum(idx)),knot_count=int(sum(idx&pinned)),
             median_response=np.median(rr[idx]),p10=np.quantile(rr[idx],.10),p90=np.quantile(rr[idx],.9),
             expected=sum(vec(r,'expected')[idx]),error=sum(loss[idx]),abs_sum=sum(abs(loss[idx])))
        summary.append(item)
        print(name,item['n'],item['knot_count'],np.round([item[s] for s in ('median_response','expected','error')],5))
    np.testing.assert_allclose(loss.sum(),-1.81698564948,atol=.001)
    write(SUMMARY,summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true')
    if parser.parse_args().extract:compute()
    summarize()
