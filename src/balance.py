"""Selection checks using only metadata. Never revise the locked pairs here."""
from collections import Counter
from math import acos, degrees, log
import numpy as np
from catalog import read,write,xyz,CAT
from field import IDS,PAIRS,DESIGN,GAIA,MEMBER,astrometry
from design import CONE,distance


def main():
    rows=read(DESIGN/'eligible.csv')
    edge=[]
    chosen={(p['near'],p['far']) for p in PAIRS}
    for a in rows:
        if a['group']!='near': continue
        for b in rows:
            if b['group']!='far' or a['sectors']!=b['sectors']: continue
            if float(a['d97'])>=float(b['d02']): continue
            u,v=xyz([a['ra'],b['ra']],[a['dec'],b['dec']])
            angle=degrees(acos(np.clip(u@v,-1,1)))
            if angle>CONE: continue
            k=(a['kic'],b['kic'])
            edge.append(dict(near=k[0],far=k[1],chosen=int(k in chosen),
                        angle_deg=angle,period_ratio=float(b['period'])/float(a['period']),
                        delta_kp=float(b['kp'])-float(a['kp'])))
    assert sum(r['chosen'] for r in edge)==len(PAIRS)
    write(DESIGN/'possible_pairs.csv',edge)
    print('Possible edges',len(edge),'far shorter',sum(r['period_ratio']<1 for r in edge))
    # Dynamic programming for extrema among maximum-cardinality feasible assignments.
    subsets={frozenset():(0,0,0.,0.)}
    for key in sorted(set(r['near'] for r in edge)):
        new=subsets.copy()
        for r in edge:
            if r['near']!=key: continue
            for used,(lo,hi,lmin,lmax) in subsets.items():
                if r['far'] in used: continue
                nxt=used|{r['far']}
                a,b,c,d=new.get(nxt,(999,-999,1e5,-1e5))
                v=int(r['period_ratio']>1)
                x=log(r['period_ratio'])
                new[nxt]=(min(a,lo+v),max(b,hi+v),min(c,lmin+x),max(d,lmax+x))
        subsets=new
    m=max(map(len,subsets))
    solutions=[a for u,a in subsets.items() if len(u)==m]
    assert m==len(PAIRS)
    solution=dict(max_pairs=m,min_far_longer=min(v[0] for v in solutions),
                  max_far_longer=max(v[1] for v in solutions),
                  min_mean_log_ratio=min(v[2] for v in solutions)/m,
                  max_mean_log_ratio=max(v[3] for v in solutions)/m)
    print(solution)
    write(DESIGN/'balance.csv',[solution])
    tab=astrometry()
    rng=np.random.default_rng(913035)
    offset=rng.normal(0,.02,8192)
    def draw(k):
        g=GAIA[k]
        px=float(g['parallax'])
        err=np.hypot(float(g['parallax_error']),.02)
        return 1/(rng.normal(px,err,len(offset))-offset)
    stats=[]
    for pair in PAIRS:
        a,b=pair['near'],pair['far']
        d=draw(b)-draw(a)
        stats.append(dict(pair=pair['pair'],near=a,far=b,dr3_kpc_near=tab[a]['d50'],
            dr3_kpc_far=tab[b]['d50'],p_order_dr3=float((d>0).mean()),
            dgap_025_kpc=np.quantile(d,.025),dgap_975_kpc=np.quantile(d,.975),
            dr3_same_bins=int(tab[a]['p_near']>=.95 and tab[b]['p_near']<=.05)))
    write(DESIGN/'pair_stability.csv',stats)


if __name__=='__main__': main()
