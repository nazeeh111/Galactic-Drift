"""Equal-hours scheduling when clock and direction calibration have shorter validity.

Keep the nonoverlapping slots and all historical nuisance terms fixed. Change
only the duration of future independent zero points and three sky coefficients.
Enumerate all four-campaign subsets for each boundary convention. Times are
barycentric design times. Day groups are not visibility or site predictions.
"""
from itertools import combinations
from collections import defaultdict
import numpy as np
from catalog import read, write
from field import OBS,OUT,Panel,astrometry,xyz,vec,BASE,DAY,DECADE
from projection import basis
from schedule import block, YEARS, UNIFORM

CAL=OUT/'calibration_span.csv'
INPUT=OUT/'nonoverlap.csv'
SPANS=(0.,14.,7.,3.,1.,.5)
PHASES=(0.,.25,.50,.75)


def groups(rows,span,phase):
    cells=defaultdict(list)
    for r in rows:
        j=int(np.floor(float(r['bkjd'])/span-phase)) if span else 0
        cells[(r['window'],j)].append(r)
    return list(cells.values())


def compress(cells,stars):
    terms=[]
    retained=0
    for subset in cells:
        ra,dec=zip(*[(stars[q['kic']]['ra'],stars[q['kic']]['dec']) for q in subset])
        n=xyz(np.array(ra),np.array(dec))
        # Independent regulation of each time cell. Skip cells in which
        # monopole + dipole saturate all rows (no floating-point ghosts).
        z=np.column_stack((np.ones(len(subset)),n-n[0]))
        rank=basis(z).shape[1]
        retained+=len(subset)-rank
        if rank==len(subset):continue
        terms.append(block(subset,stars,mode='sky'))
    a=np.linalg.qr(np.vstack(terms),mode='r') if terms else None
    return a,retained


def sigma(a):
    # Also profile 28 epoch and period terms each, and instrument slopes.
    target=a[:,-1]
    z=a[:,:-1]
    residual=target-z@np.linalg.lstsq(z,target,rcond=1.e-11)[0]
    return float(1./np.linalg.norm(residual))


def evaluate(span,phase,history,stars,slots,all_grids=None):
    years=tuple(int(y) for y in YEARS)
    future={}
    for y in years:
        cells=groups([dict(q,sa_s=1.) for q in slots if int(q['year'])==y],span,phase)
        future[y]=compress(cells,stars)
    def error(ys):
        return sigma(np.vstack([history]+[future[y][0] for y in ys if future[y][0] is not None]))
    current=sigma(history)
    uniform=error(UNIFORM)
    fixed=(2027,2028,2035,2036)
    plan=error(fixed)
    grid=[(error(ys),ys) for ys in combinations(years,4)]
    if all_grids is not None:
        all_grids[(span,phase)]=dict((ys,float(s)) for s,ys in grid)
    best=min(a for a,_ in grid)
    ties=[y for x,y in grid if abs(x-best)<1.e-6]
    optimum=ties[0]
    dim=sum(future[y][1] for y in fixed)
    if not dim: np.testing.assert_allclose(plan,current,rtol=1.e-10)
    if max(x for x,_ in grid)>current+.0001: raise ValueError('negative information gain')
    return dict(span_days=span if span else 'campaign',boundary_fraction=phase,
              free_directions=3,timing_se_s=1.,history_se=current,uniform_se=uniform,
              original_plan_se=plan,original_plan_free_rows=dim,
              original_plan_gain=1.-plan/uniform,optimal_se=best,
              optimum_gain=1.-best/uniform,first_optimal_years=' '.join(map(str,optimum)),
              ties_within_1e_6=len(ties),hour_budget=sum(float(q['hours']) for q in slots if int(q['year']) in fixed))


def direct(history,slots,span,phase,years):
    # Independent check with all new short calibration cells explicitly
    # represented in one projected design rather than QR compression.
    rows=list(history)
    for r in slots:
        if int(r['year']) not in years: continue
        t=float(r['bkjd'])
        code=int(np.floor(t/span-phase)) if span else 0
        rows.append(dict(r,window=r['window']+'_'+str(code),sa_s=1.,a_s=0.,
                         second=((t-BASE)*DAY/DECADE)**2))
    return Panel(rows).solve()['se']


def robust(grids):
    # Equal budget. Select by smallest maximum fractional loss against an
    # optimizer aware of each boundary. This is conditional on stability for
    # at least seven days. Also show a wider calibration sensitivity range.
    out=[]
    for limit in (7.,3.):
        scenarios={k:v for k,v in grids.items() if k[0]==0. or k[0]>=limit}
        floor={k:min(v.values()) for k,v in scenarios.items()}
        def criteria(ys):
            s=np.array([v[ys] for v in scenarios.values()])
            relative=np.array([v[ys]/floor[k]-1. for k,v in scenarios.items()])
            return float(max(relative)),float(np.mean(relative)),float(max(s))
        opt=min(next(iter(scenarios.values())),key=criteria)
        for label,ys in [('minimum_worst_regret',opt),('original',(2027,2028,2035,2036)),('uniform',UNIFORM)]:
            worst,mean,maximum=criteria(ys)
            for (span,phase),values in scenarios.items():
                out.append(dict(minimum_span=limit,choice=label,
                           years=' '.join(map(str,ys)),span_days=span if span else 'campaign',
                           boundary_fraction=phase,se=values[ys],best_se=floor[(span,phase)],
                           regret=values[ys]/floor[(span,phase)]-1.,worst_regret=worst,
                           mean_regret=mean,worst_se=maximum))
            print(limit,label,ys,'worst loss',round(worst,4),'worst error',round(maximum,2))
    write(OUT/'calibration_robust.csv',out)


def run():
    hist=read(OBS/'matched.csv')
    stars=astrometry()
    slots=read(INPUT)
    old,_=compress(groups(hist,0.,0.),stars)
    expected=Panel(hist).solve()['se']
    np.testing.assert_allclose(sigma(old),expected,rtol=1.e-8)
    out=[];grids={}
    for d in SPANS:
        for phi in PHASES if d else [0.]:
            result=evaluate(d,phi,old,stars,slots,grids)
            out.append(result)
            print(d,phi,result['original_plan_free_rows'],
                  *[round(result[k],3) for k in ('original_plan_se','uniform_se','optimal_se')],
                  result['first_optimal_years'],result['ties_within_1e_6'],flush=True)
    w=read(OUT/'nonoverlap_comparison.csv')[0]
    for col,key in [('original_plan_se','best_sigma'),('uniform_se','uniform_sigma')]:
        np.testing.assert_allclose(out[0][col],float(w[key]),rtol=1.e-7)
    for k in [(0.,0.),(7.,.5),(3.,0.),(1.,.25)]:
        val=direct(hist,slots,*k,UNIFORM)
        np.testing.assert_allclose(val,grids[k][UNIFORM],rtol=1.e-7)
    robust(grids)
    write(CAL,out)


if __name__=='__main__':run()
