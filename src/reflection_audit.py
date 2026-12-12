"""Explain the large survey reflection failures on the original accepted support.

The objective is piecewise quadratic in shift. Audit its global minimum
independently of the original bracket and compare the local-origin repair.
This subset was selected by the failure and is not a discovery sample.
"""
import argparse
import numpy as np
from field import DAY,OBS,SIM,ROOT,DESIGN,read,vec
from catalog import write
from photometry import kepler,tess
from timing import KEP_LC,segments,background,reflect
from extract import metadata
from local_clock import local_coordinate

CASE=ROOT/'data/exploratory/affected_windows.csv'
EVENT=SIM/'survey_event_transfer.csv'
RESULT=SIM/'reflection_branches.csv'


def select():
    return [r for r in read(EVENT) if int(r['used']) and abs(float(r['b_error_s']))>1.]


def acquire():
    bad=select()
    plan=read(DESIGN/'tess_windows.csv')
    out=[]
    for k in sorted(set(r['kic'] for r in bad)):
        active=[r for r in bad if r['kic']==k]
        data=tess(k,plan,True)
        if any(r['window'][0]=='K' for r in active): data['K']=(*kepler(k),KEP_LC,'KEB')
        for q in active:
            ep,p,dur,*_=metadata(k,q['kind'])
            t,y,e,exp,prov=data['K' if q['window'][0]=='K' else q['window']]
            n=int(q['cycle'])
            tc=ep+n*p
            i,j=np.searchsorted(t,[tc-1.35*dur,tc+1.35*dur])
            for t1,y1,e1 in zip(t[i:j],y[i:j],e[i:j]):
                out.append(dict(kic=k,kind=q['kind'],cycle=n,window=q['window'],
                   duration_s=dur*DAY,seconds=(t1-tc)*DAY,
                   relative_ppm=(y1-1.)*1.e6,error_ppm=e1*1.e6))
    write(CASE,out)


def exact(x,y,lo=-.17,hi=.17):
    """Enumerate every knot interval of sum [f_i - interp(2d-x_i)]^2.

    At a breakpoint d=(x_i+x_j)/2, one interpolation slope changes from
    m_left to m_right. Accumulate differences of quadratic coefficients,
    test interval minima and all endpoints, and rescore the best few using
    the original residuals to suppress subtractive roundoff.
    """
    f=background(x,y)[0]
    wing=abs(x)<.66
    a=x[wing]; b=f[wing]
    def direct(d):
        res=b-np.interp(2*d-a,x,f)
        return res@res
    br=(a[:,None]+x)/2.
    old=np.r_[0.,np.diff(f)/np.diff(x)]
    new=np.r_[old[1:],0.]
    # For a segment with slope m, residual r=b_i-f_j+2m(br_ij-d).
    delta=b[:,None]-f
    left=delta+2*br*old
    right=delta+2*br*new
    deltaA=np.broadcast_to(4*(new**2-old**2),br.shape)
    deltaB=4*(left*old-right*new)
    deltaC=right**2-left**2
    order=np.argsort(br.ravel(),kind='stable')
    knots=br.ravel()[order]
    cumul=lambda mat:np.cumsum(mat.ravel()[order],dtype=np.longdouble)
    A=cumul(deltaA);B=cumul(deltaB);C=cumul(deltaC)+sum((b-f[0])**2)
    low=np.maximum(lo,knots)
    high=np.minimum(hi,np.r_[knots[1:],hi])
    good=low<=high
    critical=np.divide(-B,2*A,out=low.astype(np.longdouble),where=A>0.)
    trial=np.clip(critical,low,high)
    candidates=[float(lo),float(hi)]
    for points in (trial,low):
        costs=np.where(good,(A*points+B)*points+C,np.inf)
        i=np.argpartition(costs,min(16,len(costs)-1))[:16]
        candidates.extend(float(v) for v in points[i] if lo<=v<=hi)
    cost,location=min((direct(d),d) for d in candidates)
    return location,cost,direct


def run(destination=RESULT):
    raw=read(CASE)
    output=[]
    for row in select():
        part=[r for r in raw if all(r[k]==row[k] for k in ('kic','kind','cycle','window'))]
        seconds=vec(part,'seconds')
        dur=float(part[0]['duration_s'])
        y=1.+vec(part,'relative_ppm')*1.e-6
        e=vec(part,'error_ppm')*1.e-6
        shift=float(row['shift_s'])
        results=[]
        for delta in (0.,shift):
            x=(seconds+delta)/dur
            base=reflect(x,y,e)[0]
            point,cost,fun=exact(x,y)
            u,c=local_coordinate(seconds+delta)
            local=reflect(u/dur,y,e)[0]*dur+c
            results.append((base*dur,point*dur,local,float(fun(base)-cost)))
        r0,r1=results
        output.append(dict(kic=row['kic'],kind=row['kind'],cycle=row['cycle'],window=row['window'],
            wing=row['wing'],background=row['background'],n=len(y),
            original_error_s=float(row['b_error_s']),bracket_error_s=r1[0]-r0[0]-shift,
            global_error_s=r1[1]-r0[1]-shift,local_error_s=r1[2]-r0[2]-shift,
            base_above_global=r0[3],translated_above_global=r1[3],
            base_local_minus_global_s=r0[2]-r0[1]))
    write(destination,output)
    stable=[r for r in output if not int(r['wing'])+int(r['background'])]
    print('affected, unchanged',len(output),len(stable))
    for rows in (stable,output):
        print('max abs old/local/global errors',*[round(max(abs(r[m+'_error_s']) for r in rows),7)
               for m in ('bracket','local','global')])
    print('at least one local nonglobal solution',sum(max(r['base_above_global'],
          r['translated_above_global'])>1.e-13 for r in stable))
    print('mismatch after local centering vs exact >1 s',
          sum(abs(r['base_local_minus_global_s'])>1. for r in output))
    return output


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--acquire',action='store_true')
    if args.parse_args().acquire: acquire()
    run()
