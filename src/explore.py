"""After-lock diagnostics. Never replace the frozen sample, estimator or score."""
from collections import defaultdict
import numpy as np
from field import (Panel,IDS,PAIRS,DESIGN,OUT,OBS,BASE,DAY,DECADE,Q0,vec,shared_rows,
                   nuisance,fit,onehot,MEMBER)
from catalog import read,write,WORK,ROOT
from extract import metadata,aggregate
from photometry import tess,kepler
from timing import coverage,template,segments,estimate,KEP_LC

EX=ROOT/'data/exploratory'


def expand():
    """Post hoc timing search on the system without late accepted events."""
    k='3335816'
    kt,kf,ke=kepler(k)
    plan=read(DESIGN/'tess_windows.csv')
    curves=tess(k,plan,True)
    rows=[];losses=[]
    for kind in 'PS':
        ep,p,w,*_=metadata(k,kind)
        ks=list(segments(kt,kf,ke,ep,p,w,KEP_LC))
        tr=[d for n,tc,d in ks if tc<700 and coverage(d,KEP_LC/w)]
        cache={}
        for win,(t,y,s,exp,provider) in sorted(curves.items()):
            if exp not in cache: cache[exp]=template(tr,KEP_LC/w,output_exposure=exp/w)
            # Independent coarse search on the stack for each window, inside +/- 1.2 widths.
            # Do not assign a different cycle or eclipse type.
            phase=(t-ep)-np.rint((t-ep)/p)*p
            scores=[]; steps=np.arange(-1.2,1.21,.05)
            for x in steps:
                sel=abs(phase-x*w)<.12*w
                scores.append(np.median(y[sel]) if sel.sum()>=2 else np.inf)
            d0=w*steps[np.argmin(scores)]
            for cycle,tc,d in segments(t,y,s,ep+d0,p,w,exp):
                try:
                    if not coverage(d,exp/w): raise ValueError('coverage')
                    r=estimate(d,cache[exp],w)
                except ValueError as err:
                    losses.append(str(err))
                    continue
                for m in 'ab': r[m+'_s']+=d0*DAY
                rows.append(dict(kic=k,kind=kind,cycle=cycle,window=win,bkjd=tc-d0,
                    split='test' if tc>=4167 else 'train',provider=provider,
                    recenter_s=d0*DAY,**r))
    if not rows: raise ValueError('no recoverable events')
    print('Wider search',len(rows),'events',len(losses),'rejected',
          np.quantile(vec(rows,'a_s'),[0,.5,1]))
    write(EX/'wide.csv',rows)


def robustness():
    events=read(OBS/'times.csv')
    expanded=read(EX/'wide.csv')
    augmented=[a for a in events if not (a['kic']=='3335816' and a['window'].startswith('T'))]+expanded
    p=Panel(read(OBS/'matched.csv'))
    alt=Panel(shared_rows(aggregate(augmented)),p.stars)
    out=[]
    def add(label,q,x=None,y=None):
        f=q.solve(override=x,response=y)
        out.append(dict(scenario=label,windows=len(q.rows),scale=f['theta'],sigma=f['se'],
                      chi2=f['chi2'],dof=f['dof']))
    add('locked',p)
    add('wider_3335816',alt)
    for excluded in ((1,2),(1,2,5),(2,5),(5,7)):
        subset=[r for r in p.rows if MEMBER[r['kic']][0] not in excluded]
        add('exclude_pairs_'+'_'.join(map(str,excluded)),Panel(subset,p.stars))
    # A field multiplier fitted after dropping unpaired events vs all accepted blocks.
    add('all_accepted_bins',Panel(read(OBS/'windows.csv'),p.stars))
    # Remove one late campaign at a time. Group by actual calendar clusters.
    for left,right in ((3800,4000),(4500,4800),(4800,5100),(5300,5600),(5600,5900)):
        filt=[r for r in p.rows if not left<=float(r['bkjd'])<right]
        if len(filt)<len(p.rows): add('omit_bkjd_'+str(left)+'_'+str(right),Panel(filt,p.stars))
    # Fit an approximately common distance slope independently of the benchmark.
    slopes=[]
    for i in range(8):
        q=Panel([row for row in p.rows if MEMBER[row['kic']][0]!=i],p.stars)
        f=q.solve(override=q.tau*q.star('d50'))
        slopes.append(dict(omit_pair=i,slope_A0_per_kpc=f['theta'],sigma_A0_per_kpc=f['se']))
    jk=np.std([r['slope_A0_per_kpc'] for r in slopes[1:]])*np.sqrt(6.)
    print('slope jackknife scale',jk)
    write(OUT/'distance_slopes.csv',slopes)
    # Arithmetic pairwise differences between separate fits retain unshared clock errors.
    singles={r['kic']:r for r in read(OUT/'single.csv')}
    pairs=[]
    for pair in PAIRS:
        near,far=[singles[pair[k]] for k in ('near','far')]
        pairs.append(dict(pair=pair['pair'],expected_A0=float(far['expected_A0'])-float(near['expected_A0']),
          fitted_A0=float(far['measured_A0'])-float(near['measured_A0']),
          sigma_A0=np.hypot(float(far['sigma_A0']),float(near['sigma_A0']))))
    write(OUT/'separate_differences.csv',pairs)
    write(OUT/'robustness.csv',out)
    for a in out: print(a['scenario'],round(a['scale']),round(a['sigma']))


def corr():
    ref=read(OBS/'matched.csv')
    raw=read(WORK/'corr/matched.csv')
    key=lambda r:(r['kic'],r['kind'],r['window'])
    a={key(r):r for r in raw}
    common=[r for r in ref if key(r) in a]
    peer=[a[key(r)] for r in common]
    write(EX/'corr_matched.csv',peer)
    test_corr()


def test_corr():
    ref=read(OBS/'matched.csv')
    peer=read(EX/'corr_matched.csv')
    ids={(r['kic'],r['kind'],r['window']) for r in peer}
    common=[r for r in ref if (r['kic'],r['kind'],r['window']) in ids]
    rows=[]
    for label,tab in [('detrended',common),('corrected',peer)]:
        for m in 'ab':
            z=Panel(tab,method=m).solve()
            rows.append(dict(series=label,method=m,shared=len(tab),scale=z['theta'],sigma=z['se'],
                             chi2=z['chi2'],dof=z['dof']))
    write(OUT/'alternate_reduction.csv',rows)
    print(rows)


if __name__=='__main__':
    import sys
    if '--corr' in sys.argv: corr()
    elif '--offline' in sys.argv:
        robustness()
        test_corr()
    else:
        expand()
        robustness()
