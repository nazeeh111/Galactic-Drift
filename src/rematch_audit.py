"""Post-disclosure decomposition. Never used to change masked predictions.

For paired reductions y and y' with influences h and h', split the change
into h times the measured shift, and (h'-h) times y'. Reconstruct the true
injected mean times independently of the perturbed photometry. Keep the
companion plus asymmetric feature as a stress test, not a calibrated shift.
"""
from collections import defaultdict
import numpy as np
from catalog import read,write
from field import SIM,DAY,BASE
from dr3_validation import ValidationPanel,stars
from rematch_blind import PUBLIC,SCORE,MASK,records,assignment
from shape_test import latent
from blind import digest

SUMMARY=SIM/'rematch_transfer.csv'
DETAIL=SIM/'rematch_sources.csv'


def key(q):
    return tuple(q[k] for k in ('kic','kind','window'))


def known_changes(data):
    seed=PUBLIC.read_bytes()
    tags,sign=assignment(seed)
    p=ValidationPanel([dict(q,second=((float(q['bkjd'])-BASE)/3652.5)**2) for q in data],stars(),'a')
    cases=latent(p,np.random.default_rng(int(digest(seed)[:16],16)),sign)
    by=defaultdict(list)
    for j,q in enumerate(data):by[key(q)].append(j)
    return tags,by,{k:u+v for k,(u,v,_) in cases.items()}


def split():
    data=read(MASK)
    tags,by,change=known_changes(records())
    out=[];details=[]
    for support in ('prescribed','recentered'):
        sample=[r for r in data if r['support']==support]
        ref=[r for r in sample if r['tag']=='base']
        groups=[by[key(q)] for q in ref]
        if any(len(j)!=int(q['n']) for j,q in zip(groups,ref,strict=True)):
            raise ValueError('need the same accepted events')
        tab=stars()
        for m in 'ab':
            a=ValidationPanel(ref,tab,m)
            h=a.solve()['h']
            for rec in read(SCORE):
                if rec['support']!=support or rec['method']!=m:continue
                case=tags[rec['tag']]
                if case!=rec['case']:raise ValueError('mask assignment changed')
                if case=='companion':continue
                test=[r for r in sample if r['tag']==rec['tag']]
                if list(map(key,test))!=list(map(key,ref)):raise ValueError('window order')
                b=ValidationPanel(test,tab,m)
                g=b.solve()['h']
                truth=np.array([change[case][j].mean() for j in groups])
                eps=b.y-a.y-truth
                ideal=h*truth
                timing=h*eps
                weights=(g-h)*b.y
                fixed=sum(ideal)+sum(timing)
                refit=fixed+sum(weights)
                np.testing.assert_allclose([sum(ideal),fixed,refit],
                         [float(rec[k]) for k in ('truth','fixed','refit')],rtol=1.e-6,atol=2.e-5)
                ident=dict(support=support,method=m,case=case)
                def stats(j):
                    return dict(ideal=sum(ideal[j]),timing_error=sum(timing[j]),
                                weight_change=sum(weights[j]),max_window_error_ms=1000.*max(abs(eps[j])))
                out.append(dict(**ident,**stats(slice(None)),fixed=fixed,refit=refit))
                for k in np.unique(a.id):
                    details.append(dict(**ident,kic=k,**stats(a.id==k)))
    return out,details


if __name__=='__main__':
    table,stars_table=split()
    write(SUMMARY,table)
    write(DETAIL,stars_table)
