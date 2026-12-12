"""Exploratory extraction after clipping was observed in the locked trace search.

Never replace the predeclared measurements. Use measured intensity centers
with an expanded search and two passes. Report sensitivity to changing the
read aperture, the dispersion band and the treatment of quality flags.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from catalog import read,write,ROOT
from field import OBS,OUT,vec
from scan_flux import stripe,repair,EVENTS,READS,Y
from hst_ima import FOLDER,VALID,scans
from scan_timing import estimate
from scan_disk import fit

EXPERIMENT=ROOT/'data/exploratory/hst_recentered.csv'


def refine(frame,guess,half):
    line=np.median(frame[:,112:172],axis=1)
    # Refine the trace twice. All starts are the locked detector prediction.
    y=guess
    for padding in (15.,7.):
        dy=abs(Y-y)
        band=dy<half+padding
        outer=(dy>half+padding+1.)&(dy<half+padding+7.)
        if outer.sum()<6: raise ValueError('few background pixels')
        bg=np.median(line[outer])
        a=line[band]-bg
        sig=1.4826*np.median(abs(line[outer]-bg))
        signal=np.maximum(0.,a-1.5*sig)
        if signal.sum()<=0: raise ValueError('nonpositive trace')
        y=signal@Y[band]/signal.sum()
    return y


def alternative(r,h,t,img,dq):
    sign=1 if h['POSTARG2']>0 else -1
    end=152.+h['POSTARG2']/.121+3.
    width=abs(h['SCAN_LEN'])/.121
    start=end-sign*width
    rates={'new':0.,'narrow':0.,'broad':0.,'spectrum':0.,'dq_keep':0.}
    shifts=[]
    for i in range(2,len(t)):
        frac=(t[i]+t[i-1])/(2*t[-1])
        guess=start+(end-start)*frac
        half=width*(t[i]-t[i-1])/(2*t[-1])
        raw=img[i]-img[i-1]
        arr,mask,outlier=repair(raw,dq[i]|dq[i-1])
        y=refine(arr,guess,half)
        shifts.append(y-guess)
        for key,pad,xrange in [('new',6,(112,172)),('narrow',4,(112,172)),('broad',9,(112,172)),
                               ('spectrum',6,(82,182)),('dq_keep',6,(112,172))]:
            use=arr
            if key=='dq_keep':
                # Preserve high-count zero-read corrections unless saturated or an outlier.
                keep=((dq[i]|dq[i-1])&2048!=0)&(((dq[i]|dq[i-1])&~2048)==0)&(~outlier)
                use=np.where(keep,raw,arr)
            rates[key]+=stripe(use,y,half+pad,xrange)[0]/(t[-1]-t[1])
    return dict(dataset=r['dataset'],visit=r['visit'],kic=r['kic'],n_diffs=len(shifts),
                median_dy=np.median(shifts),max_abs_dy=np.max(abs(np.array(shifts))),
                **{k+'_rate':v for k,v in rates.items()})


def extract(v):
    target=FOLDER/('alt'+v+'.csv')
    rows=[]
    for r,d,h,t,y,e,q in scans(v):
        rows.append(alternative(r,h,t,y,q))
    write(target,rows)
    print('Recentered',v,len(rows),np.round(np.quantile(vec(rows,'median_dy'),[0,.5,1]),2),flush=True)


def summarize():
    wide={r['dataset']:r for r in read(EXPERIMENT)}
    records=read(EVENTS)
    reads=read(READS)
    fits=[]; flags=[]
    for v in VALID:
        part=[{**r,**wide[r['dataset']]} for r in records if r['visit']==v]
        sub=[r for r in reads if r['visit']==v]
        r=vec(part,'new_rate')/vec(part,'center_rate')
        near=vec(part,'direction')>0
        flags.append(dict(visit=v,kic=part[0]['kic'],n=len(part),n_reads=len(sub),
            clipped=int(sum(abs(vec(sub,'trace_offset'))>4)),
            frac_replaced=sum(vec(part,'replaced'))/sum(vec(part,'pixel_samples')),
            frac_sat=sum(vec(part,'saturated_samples'))/sum(vec(part,'pixel_samples')),
            peak_dy=max(vec(part,'max_abs_dy')),median_ratio=np.median(r),
            direction_ratio=np.median(r[near])/np.median(r[~near]),
            weighted_delay_min_s=min(vec(part,'photon_minus_fullmid_s')),
            weighted_delay_max_s=max(vec(part,'photon_minus_fullmid_s'))))
        for rate in ('center','new','narrow','broad','spectrum','dq_keep'):
            a=estimate(part,method='A',baseline='orbit',rate=rate)
            b=estimate(part,method='B',baseline='direction',rate=rate)
            c=fit(part,model='ramp',rate=rate)[0]
            fits.append(dict(kic=part[0]['kic'],visit=v,rate=rate,
                 a_orbit_s=a['delta_s'],a_flag=a['flag'],b_direction_s=b['delta_s'],b_flag=b['flag'],
                 disk_ramp_s=c['delta_s'],disk_flag=c['flag'],disk_local_s=c['local_s'],disk_rms_ppm=c['rms_ppm']))
        print(v,[(r['rate'],round(r['disk_ramp_s'],3)) for r in fits if r['visit']==v],flush=True)
    write(OUT/'hst_aperture_checks.csv',fits)
    write(OUT/'hst_quality.csv',flags)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',choices=VALID+('extract','combine','summary'))
    option=ap.parse_args().step
    if option in VALID: extract(option)
    elif option=='extract':
        for v in VALID: extract(v)
    elif option=='combine':
        write(EXPERIMENT,[r for v in VALID for r in read(FOLDER/('alt'+v+'.csv'))])
    else: summarize()
