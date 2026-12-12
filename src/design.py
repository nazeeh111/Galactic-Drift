"""Sample definition using only published catalog metadata. No eclipse residuals."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from catalog import ROOT,CAT,read,write,xyz
from physical import Galactic,shk

OUT=ROOT/'data/design'
SPLIT=.75
CONE=3.5


def distance(plx,err,offset=0.,L=1.35):
    """Numerical posterior on kpc with an explicit EDSD prior and parallax likelihood."""
    r=np.geomspace(.02,15.,32768)
    sd=np.hypot(err,.020)
    # quadrature on log r contributes an additional factor r
    lp=3*np.log(r)-r/L-.5*((plx-offset-1/r)/sd)**2
    cdf=np.cumsum(np.exp(lp-np.max(lp)))
    cdf=(cdf-.5*np.diff(cdf,prepend=0))/cdf[-1]
    return np.interp([.025,.16,.50,.84,.975],cdf,r),np.interp(SPLIT,r,cdf)


def selection(row):
    if not row['plx']: return None,'missing_parallax'
    plx,err,ruwe=map(float,[row[k] for k in ('plx','eplx','ruwe')])
    if plx<10*err or ruwe>=1.4: return None,'astrometry'
    if not all(row[k] and float(row[k])>0 for k in ['pw','sw','pd','sd']): return None,'shape'
    phase=(float(row['sp'])-float(row['pp']))%1
    if abs(phase-.5)>=.01: return None,'phase'
    d,p=distance(plx,err)
    if .05<p<.95: return None,'uncertain_bin'
    result=dict(kic=row['kic'],tic=row['tic'],sectors=row['sectors'],
                phase=round(phase,8),d02=d[0],d16=d[1],d50=d[2],d84=d[3],d97=d[4],
                prob_near=p,group='near' if p>=.95 else 'far')
    for k in ('ra','dec','l','b','pmra','pmdec','period','kp','neighbors','plx','eplx'):
        result[k]=float(row[k])
    ar,az=Galactic(result['l'],result['b'],d[2])
    result.update(a_plane=ar,a_z=az,gal=ar+az,shk=shk(result['pmra'],result['pmdec'],d[2]))
    return result, 'eligible'


def match(rows):
    near=[r for r in rows if r['group']=='near']
    far=[r for r in rows if r['group']=='far']
    def directions(sample):
        return xyz(*zip(*[(r['ra'],r['dec']) for r in sample]))
    angle=np.rad2deg(np.arccos(np.clip(directions(near)@directions(far).T,-1,1)))
    cost=np.full_like(angle,10000.)
    for i,a in enumerate(near):
        for j,b in enumerate(far):
            if a['sectors']!=b['sectors'] or angle[i,j]>CONE: continue
            if b['d02']<=a['d97']: continue
            cost[i,j]=angle[i,j]+.5*abs(np.log(a['period']/b['period']))+.25*abs(a['kp']-b['kp'])
    pairs=[]
    for i,j in zip(*linear_sum_assignment(cost)):
        if cost[i,j]>100: continue
        a,b=near[i],far[j]
        pairs.append(dict(pair=len(pairs)+1,near=a['kic'],far=b['kic'],sectors=a['sectors'],
            angle_deg=angle[i,j],cost=cost[i,j],near_kpc=a['d50'],far_kpc=b['d50'],
            dgal=b['gal']-a['gal'],dshk=b['shk']-a['shk']))
    return pairs


def build():
    from collections import Counter
    eligible,log=[],[]
    cat=read(CAT)
    assert len(set(r['kic'] for r in cat))==len(set(r['tic'] for r in cat))==len(cat)
    for r in cat:
        entry,status=selection(r)
        log.append(dict(kic=r['kic'],tic=r['tic'],status=status))
        if entry: eligible.append(entry)
    pairs=match(eligible)
    print(Counter(i['status'] for i in log))
    print(len(eligible),'eligible,',len(pairs),'pairs')
    write(OUT/'selection.csv',log)
    write(OUT/'eligible.csv',eligible)
    write(OUT/'pairs.csv',pairs)
    return pairs


if __name__=='__main__': build()
