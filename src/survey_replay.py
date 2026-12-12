"""Offline survey checks, including an independent replay from individual events.

Window-table verification re-estimates the two masked trials. The event replay
starts one level earlier and translates individual *measured times*, with
the original error estimates, through the post hoc estimator. No injected
light-curve or astro timing record is written to data/.
"""
import numpy as np
from catalog import WORK,read,write
from field import OBS, SIM, vec
import field_challenge as original
import local_clock as repaired
from types import SimpleNamespace


def identity(q):
    return q['kic'],q['kind'],q['cycle'],q['window']


def reaggregate():
    # Construct the anonymous assignments at every original event first.
    # Join to the post hoc sample by the complete event key, never by row order.
    path=WORK/'event_replay'
    path.mkdir(exist_ok=True,parents=True)
    sample=read(OBS/'times.csv')
    seed=repaired.PUBLIC.read_bytes()
    changes=repaired.additions(sample,seed)
    shift={identity(q):s for q,s in zip(sample,changes,strict=True)}
    base=read(repaired.REFERENCE)
    ids=set(map(identity,base))
    if len(ids)!=len(base) or len(shift)!=len(sample) or not ids<=shift.keys():
        raise ValueError('duplicate or unmatched event')
    if len(sample)!=8497 or len(base)!=8480:
        raise ValueError('local membership changed')
    stack=[]
    for j,tag in enumerate(['base']+repaired.TAGS):
        events=[]
        for r in base:
            change=shift[identity(r)][j-1] if j else 0.
            events.append({**r,'a_s':float(r['a_s'])+change,'b_s':float(r['b_s'])+change})
        stack.extend(dict(tag=tag,**q) for q in repaired.aggregate(events))
    source=path/'windows.csv'
    write(source,stack)
    # Estimates from shifts of individual times should reproduce refitting the
    # original exposures when the fitter is translation-equivariant.
    saved=read(repaired.REDUCED)
    keys=('tag','kic','kind','window','n')
    if any(any(str(b[k])!=str(a[k]) for k in keys)
           for a,b in zip(stack,saved,strict=True)):
        raise ValueError('shared window membership changed')
    for k in ('a_s','b_s','sa_s','sb_s'):
        np.testing.assert_allclose(vec(stack,k),vec(saved,k),atol=1.e-5,rtol=1.e-8)
    repaired.predict(source,path/'pred.csv')
    repaired.score(seed,path/'pred.csv',path/'scores.csv')
    repaired.check(path/'scores.csv')


def verify():
    print('Checking original survey masks and the known clock failure',flush=True)
    original.run('verify',1)
    for method,threshold in [('a',.30),('b',3000.)]:
        change=next(q for q in read(original.SCORED) if q['case']=='clock' and q['method']==method)
        if abs(float(change['adaptive_change']))<threshold:
            raise ValueError('lost the original clock failure')
    print('Checking new masked survey estimates before event-level replay',flush=True)
    repaired.main(SimpleNamespace(step='verify'))
    print('Replaying from 8480 individual measured eclipse times',flush=True)
    reaggregate()
    print('PASS full-survey window checks and independent event replay',flush=True)


if __name__=='__main__':
    verify()
