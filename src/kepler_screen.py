"""Reconstruct the historical morphology/phase cut and bound the timing count.

The 2019 Villanova export includes depth and width but no adopted ingress
times or scatter from the team's custom selection. Retain every scenario.
"""
import argparse
import csv
import hashlib
import urllib.request
import numpy as np
from catalog import WORK,ROOT,read,write
from physical import DAY
from timing import KEP_LC

URL='https://keplerebs.villanova.edu/results/?q=%7B%22sort%22:%22p%22,%22kics%22:[],%22campaign%22:[%22-2%22],%22etvlong%22:true,%22cols%22:[%22sdepth%22,%22glon%22,%22scdata%22,%22bjd0%22,%22morph%22,%22glat%22,%22pdepth%22,%22kic%22,%22lcdata%22,%22keff%22,%22p%22,%22sep%22,%22pwidth%22,%22swidth%22,%22figs%22,%22bjd0err%22,%22perr%22,%22kmag%22],%22etvshort%22:true,%22incat1%22:true,%22kois%22:[]%7D&format=csv'
SLICE=WORK/'kepler_candidates.csv'
DIGEST=ROOT/'results/kepler_screen.sha256'
FIELDS='kic,period,pdepth,sdepth,pwidth,swidth,sep,morph,kmag'.split(',')


def filter_export(text):
    rows=list(csv.DictReader(text[text.index('#KIC,'):].replace('#KIC,','kic,',1).splitlines()))
    if len(rows)!=2920: raise ValueError('unexpected KEBC revision')
    detached=[r for r in rows if 0<=float(r['morph'])<.5]
    subset=[{k:r[k] for k in FIELDS} for r in detached if .49<float(r['sep'])<.51]
    if len(detached)!=1408 or len(subset)!=425: raise ValueError('screen changed')
    if any(r['kic']=='4144236' for r in subset): raise ValueError('missing secondary changed')
    write(SLICE,subset)


def lower_noise(kp):
    """Jenkins et al. ApJL 713 L120, LC instrumental lower envelope."""
    n=3.46e8*10.**(.4*(12.-kp))
    return np.sqrt(n+7.e6*max(1.,kp/14.)**4)/n


def timing_error(width,edge,depth,sigma,exp=KEP_LC*DAY):
    """Continuous cadence Fisher error. Includes overlapping smeared edges.

    The exposure-averaged derivative is piecewise linear. Integrate its
    square exactly on each interval between changes of slope.
    """
    if not 0<edge<=width/2 or min(depth,sigma,exp)<=0: raise ValueError('invalid trapezoid')
    change=np.array([0,edge,width-edge,width])
    knots=np.unique(np.r_[change-exp/2,change+exp/2])
    def shape(t):
        return np.clip(np.minimum(t,width-t)/edge,0.,1.)
    g=(shape(knots+exp/2)-shape(knots-exp/2))/exp
    norm=np.diff(knots)@(g[1:]**2+g[:-1]**2+g[1:]*g[:-1])/3.
    return sigma/depth*np.sqrt(exp/norm)


def screen(record=False):
    rows=sorted(read(SLICE),key=lambda r:int(r['kic']))
    if len(rows)!=425 or len(set(r['kic'] for r in rows))!=len(rows):
        raise ValueError('unexpected number or duplicate')
    value='\n'.join(','.join(r[k] for k in FIELDS) for r in rows)+'\n'
    digest=hashlib.sha256(value.encode('ascii')).hexdigest()
    if record and not DIGEST.exists(): DIGEST.write_text(digest+'\n')
    if DIGEST.read_text().strip()!=digest: raise ValueError('catalog changed')
    wind={a['kic'] for a in read(ROOT/'simulations/windemuth.csv') if abs(float(a['quad_tide_s']))<.1}
    matched={a['kic'] for a in read(ROOT/'data/design/geometry.csv')}
    print('KEBC',len(rows),'matched',len(matched.intersection(r['kic'] for r in rows)),
          'missing',matched.difference(r['kic'] for r in rows))
    scenarios=[]
    for f in (.10,.25,.45):
        for label in ('lower','100','200','400'):
            targets=[]
            for r in rows:
                kp=float(r['kmag'])
                if kp<=0 and label=='lower': continue
                error=lower_noise(kp) if label=='lower' else float(label)*1.e-6
                period=float(r['period'])
                # Assumed contact-to-contact width and ingress fraction.
                width=float(r['pwidth'])*period*DAY
                single=timing_error(width,f*width,float(r['pdepth']),error)
                count=max(1,int(np.floor(.9*1470./period)))
                stack=single/np.sqrt(count)
                targets.append(dict(kic=r['kic'],per_event_s=single,coadded_s=stack,
                  predicted_10yr_s=stack*np.sqrt(1+12*(3652.5/1470.)**2),
                  windemuth_below_100ms=int(r['kic'] in wind),matched=int(r['kic'] in matched)))
            if f==.25 and label in ('lower','400'):
                write(ROOT/('simulations/kepler_'+label+'.csv'),targets)
            scenarios.append(dict(ingress_fraction=f,ppm=label,n=len(targets),
                single_le_1=sum(r['per_event_s']<=1 for r in targets),
                coadd_le_1=sum(r['coadded_s']<=1 for r in targets),
                coadd_le_half=sum(r['coadded_s']<=.5 for r in targets),
                extrapolate_le_1=sum(r['predicted_10yr_s']<=1 for r in targets),
                coadd_le_1_overlap=sum(r['coadded_s']<=1 and r['windemuth_below_100ms'] for r in targets)))
    write(ROOT/'results/kepler_counts.csv',scenarios)
    return scenarios


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    if args.fetch and not SLICE.exists():
        WORK.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL,timeout=180) as f: filter_export(f.read().decode())
    screen(args.record)
