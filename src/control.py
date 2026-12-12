"""Time a planet-hosting binary as a positive contamination control."""
from collections import Counter
import argparse
import numpy as np
from catalog import ROOT, WORK, write
from timing import KEP_LC, segments, coverage, estimate, template
from pilot import EP,P


def run(reveal=False):
    t,y,e=np.loadtxt(WORK/'kepler34.csv',delimiter=',').T
    if not reveal:
        m=t<1100.
        t,y,e=t[m],y[m],e[m]
    rows=[]; status=Counter()
    for kind,phase,width in [('P',0.,.24),('S',.6207,.54)]:
        ex=KEP_LC/width
        ev=list(segments(t,y,e,EP+phase*P,P,width,KEP_LC))
        model=template([d for n,tc,d in ev if tc<500. and coverage(d,ex)],ex)
        for n,tc,d in ev:
            if not coverage(d,ex):
                status['coverage']+=1
                continue
            try: r=estimate(d,model,width)
            except ValueError as error:
                status[str(error)]+=1
                continue
            rows.append(dict(kic='8572936',kind=kind,cycle=n,bkjd_calc=tc,
                             split='template' if tc<500 else ('train' if tc<1100 else 'test'),**r))
    print('kept',len(rows),'rejects',status)
    for kind in 'PS':
        for split in ['template','train','test']:
            part=[r for r in rows if r['kind']==kind and r['split']==split]
            if not part: continue
            a,b,s=[np.array([r[n] for r in part]) for n in ('a_s','b_s','sa_s')]
            print(kind,split,len(a),np.round([np.median(a),np.std(a),np.median(s),np.median(abs(b-a))],3))
    write((ROOT/'data/observations/kepler34.csv' if reveal else WORK/'k34_train.csv'),rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reveal',action='store_true')
    run(parser.parse_args().reveal)
