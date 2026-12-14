"""Sensitivity to the uncertain, overlapping light-time solution on KIC 10686876.

Apply the geometric delay before averaging. Keep exactly the same stars,
weights and windows as the exploratory recentered solution. The catalog
period difference is in the fitted ephemeris space. This cannot supply a
new prediction or an independent likelihood for the outer orbit.
"""
from collections import defaultdict
import numpy as np
from catalog import read,write
from field import OUT,vec
from dr3_validation import ValidationPanel,stars,KEPLER,HERE,new_rows
from pair_follow import common,FAR
from pair_diagnostics import light_time


def key(q):
    return q['kic'],q['kind'],q['window']


def check():
    output=[]
    for m in 'abg':
        events=read(KEPLER)+common()
        bins=defaultdict(list)
        for q in events:
            if q['kic']==FAR and (m!='g' or q['global_flag']=='ok'):
                bins[key(q)].append(q)
        early=read(HERE/f'conditioning_{m}.csv')
        late=new_rows(common(),m)
        p=ValidationPanel(early+late,stars(),m)
        delay=np.zeros(len(p.y))
        for j,r in enumerate(p.rows):
            if r['kic']!=FAR:continue
            data=bins[key(r)]
            if len(data)!=int(r['n']):raise ValueError('mask')
            delay[j]=light_time(vec(data,'bkjd')).mean()
        original=p.y.copy()
        for sign in (0.,1.,-1.):
            p.y=original-sign*delay
            for name,f in [('joint',p.solve()),('matched',p.difference('sky'))]:
                if sign==0.:
                    prev=next(r for r in read(OUT/'pair_recentered.csv') if r['method']==m and r['model']==name)
                    np.testing.assert_allclose(f['theta'],float(prev['scale']),rtol=1.e-6)
                np.testing.assert_allclose(f['theta'],f['h']@original-sign*(f['h']@delay),rtol=1.e-7,atol=1.e-6)
                output.append(dict(method=m,fit=name,removed_factor=sign,
                                    scale=f['theta'],formal_se=f['se'],chi2=f['chi2'],dof=f['dof']))
    return output


if __name__=='__main__':
    write(OUT/'orbit_sensitivity.csv',check())
