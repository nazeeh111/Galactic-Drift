"""Trace the revealed survey clock response to individual fixed-window events."""
import numpy as np
from field import OBS,OUT,SIM,IDS,DAY,Panel,read,vec
from catalog import WORK,write
from field_challenge import assignments,PUBLIC,inputs,ARCHIVED
from blind import clock_vector
from timing import reflect,background

def audit(path=WORK/'survey_blind'):
    cases,sgn=assignments(PUBLIC.read_bytes())
    clock=next(k for k,c in cases.items() if c=='clock')
    signal=next(k for k,c in cases.items() if c=='signal')
    rows=read(OBS/'times.csv')
    base=Panel(rows)
    drift=sum(clock_vector(base))
    tab=[r for r in read(ARCHIVED) if r['tag']=='base']
    key=lambda r:(r['kic'],r['kind'],r['window'])
    ix={key(r):i for i,r in enumerate(tab)}
    weights={}
    for m in 'ab':
        p=Panel(tab,method=m)
        weights[m]=p.solve()['h']/vec(tab,'n')
    allrows=[]
    for k in IDS:
        which=np.flatnonzero(base.id==k)
        matched={int(r['index']):r for r in read(path/(k+'.csv'))}
        ids={(rows[j]['kind'],int(rows[j]['cycle'])):i for i,j in enumerate(which)}
        for label,data,width,exp,model in inputs(k):
            if label not in ids:continue
            i=ids[label]
            j=which[i];r=rows[j]
            if i not in matched:continue
            x,y,err=data
            change=drift[j]/(width*DAY)
            u=x+change
            nwing=int(np.sum((abs(x)<.66)!=(abs(u)<.66)))
            nbase=int(np.sum((abs(x)>.85)!=(abs(u)>.85)))
            result=matched[i]
            record=dict(kic=k,kind=r['kind'],cycle=r['cycle'],window=r['window'],
                 shift_s=drift[j],wing=nwing,background=nbase,used=int(key(r) in ix))
            for m in 'ab':
                dev=float(result[clock+'_'+m+'_s'])-float(r[m+'_s'])-drift[j]
                dcos=float(result[signal+'_'+m+'_s'])-float(result[clock+'_'+m+'_s'])-sgn*base.x[j]
                h=weights[m][ix[key(r)]] if key(r) in ix else 0.
                record.update({m+'_error_s':dev,m+'_leakage':h*dev,m+'_signal_error_s':dcos,
                               m+'_signal_leakage':h*dcos})
            allrows.append(record)
    allrows.sort(key=lambda r:abs(r['b_leakage']),reverse=True)
    write(SIM/'survey_event_transfer.csv',allrows)
    summary(allrows)


def summary(allrows=None):
    if allrows is None: allrows=read(SIM/'survey_event_transfer.csv')
    out=[]
    for m in 'ab':
        effect=vec(allrows,m+'_leakage')
        error=vec(allrows,m+'_error_s')
        used=vec(allrows,'used')>0
        wing=vec(allrows,'wing')>0
        bg=vec(allrows,'background')>0
        for label,s in [('all',used),('wing_only',wing&~bg&used),('baseline_only',bg&~wing&used),
                        ('both',wing&bg&used),('unchanged',~(wing|bg)&used)]:
            out.append(dict(method=m,subset=label,n=int(s.sum()),over_1s=int(sum(s&(abs(error)>1.))),
                max_abs_s=float(np.max(abs(error[s]),initial=0.)),scale_leakage=effect[s].sum(),
                sum_abs_scale=sum(abs(effect[s]))))
    write(SIM/'survey_diagnostic.csv',out)
    for r in out:print(r['method'],r['subset'],r['n'],r['over_1s'],
          round(r['max_abs_s'],6),round(r['scale_leakage'],6))


if __name__=='__main__':
    import sys
    if '--summary' in sys.argv: summary()
    else: audit()
