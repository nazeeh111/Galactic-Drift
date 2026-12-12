"""Post-lock test of a single uncounted cycle in the intermission gap.

Use independent polynomial ephemerides in *cycle number*, allowing
unrestricted secular curvature in each stream. This is a relative ranking
under a smooth-orbit model. It is not an absolute cycle guarantee.
"""
from collections import defaultdict
import numpy as np
from field import IDS,OBS,OUT,DAY,Panel,CATALOG,vec,read
from catalog import write
from projection import residual


def audit():
    windows=read(OBS/'windows.csv')
    groups=defaultdict(list)
    for r in read(OBS/'times.csv'):
        groups[r['kic'],r['kind'],r['window']].append(int(r['cycle']))
    out=[]
    for k in IDS:
        period=float(CATALOG[k]['period'])*DAY
        for kind in 'PS':
            rows=[r for r in windows if r['kic']==k and r['kind']==kind]
            mid=vec(rows,'bkjd')
            tess=np.array([r['window'][0]=='T' for r in rows])
            a=[np.asarray(groups[k,kind,r['window']],float) for r in rows]
            for m in 'ab':
                sig=vec(rows,'s'+m+'_s')
                y=vec(rows,m+'_s')
                for deg in (1,2,3):
                    for tie in (False,True):
                        candidates={}
                        for shift in (0,-1,1):
                            cycles=[(u+shift*t)/1000. for u,t in zip(a,tess)]
                            z=np.array([[np.mean(v**j) for j in range(deg+1)] for v in cycles])
                            # A separate mission epoch and lower time powers
                            # absorb a re-indexing of the polynomial exactly.
                            if tie: z=np.column_stack((z,z[:,:deg]*tess[:,None]))
                            resp=(y-period*shift*tess)/sig
                            delta=residual(z/sig[:,None],resp)
                            candidates[shift]=float(delta@delta)
                        ref=candidates[0]
                        scale=max(1.,ref/max(1,len(rows)-1-deg))
                        best=min(candidates[-1],candidates[1])-ref
                        out.append(dict(kic=k,kind=kind,method=m,degree=deg,
                           mission_freedom='lower_powers' if tie else 'none',nK=int(sum(~tess)),
                           nT=int(sum(tess)),chi2=ref,delta_minus=candidates[-1]-ref,
                           delta_plus=candidates[1]-ref,min_delta=best,scaled_min_delta=best/scale))
    write(OUT/'cycle_alternatives.csv',out)
    for deg in (1,2,3):
        g=[r for r in out if r['nT'] and r['degree']==deg and r['mission_freedom']=='none']
        print(deg,len(g),'connected trials, smallest delta chi-square',
              min(x['min_delta'] for x in g),'smallest residual scaled',min(x['scaled_min_delta'] for x in g))
    print('No TESS events',sorted(set(r['kic']+r['kind'] for r in out if not r['nT'])))
    ties=[r for r in out if r['mission_freedom']=='lower_powers']
    print('Reindexing with flexible mission ties, max relative discrepancy',
          max(abs(r[k])/max(1.,r['chi2']) for r in ties for k in ('delta_minus','delta_plus')))

if __name__=='__main__': audit()
