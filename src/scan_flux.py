"""Independent extractions of the G141 scan series. No injected flux.

Two spatial apertures and one end-read aperture use background estimates
on the same detector sides. These share pixels and can have correlated
errors. This is exploratory white-light photometry, not a spectrophotometric
calibration. Pixel coordinates below are zero based.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from hst_ima import scans,VALID,FOLDER
from hst_orbit import VECTORS
from go17505 import FOLLOW
from field import OBS,DAY,vec
from catalog import read,write

# Instrument-frame axis. Avoid reference pixels, the grism edges and part
# of the saturated off-target spectrum in the development visit.
BANDS={'center':(112,172),'wide':(82,182),'blue':(92,132),'red':(132,172)}
Y=np.arange(266.)
# Bad, hot, unstable, non-linear and saturation flags. The full DQ plane
# is retained in summary counts. Apply identical rules across visits.
BAD=1|2|4|8|16|32|128|256|512|1024|2048|4096|8192|16384
EVENTS=OBS/'hst_photometry.csv'
READS=OBS/'hst_differences.csv'


def repair(raw,flags):
    # Smooth only in dispersion. Replace flagged or isolated extreme pixels.
    mid=median_filter(np.nan_to_num(raw),size=(1,7),mode='nearest')
    outlier=abs(raw-mid)>12.*np.sqrt(abs(mid)+2.*21.**2)
    bad=((flags&BAD)!=0)|~np.isfinite(raw)|outlier
    return np.where(bad,mid,raw),bad,outlier


def stripe(frame,mid,half,cols):
    x1,x2=cols
    block=frame[:,x1:x2]
    u=Y-mid
    low=(u< -half-2.)&(u>= -half-9.)
    high=(u>half+2.)&(u<=half+9.)
    if min(low.sum(),high.sum())<3: raise ValueError('edge_background')
    # Linear interpolation of the two background strips, by column.
    a=np.median(block[low],axis=0)
    b=np.median(block[high],axis=0)
    bg=a+(b-a)*(-u[low].mean())/(u[high].mean()-u[low].mean())
    w=np.clip(half+.5-abs(u),0.,1.)
    total=(w@block).sum()
    return total-w.sum()*bg.sum(), w.sum()*bg.sum(),w


def locate(frame,expected,half):
    # Independently center each difference near the predicted read position.
    # Only the center spectral columns inform this shift.
    profile=np.median(frame[:,112:172],axis=1)
    win=abs(Y-expected)<half+5.5
    wings=(abs(Y-expected)>=half+6.)&(abs(Y-expected)<half+14.)
    noise=np.median(profile[wings])
    weight=np.maximum(profile[win]-noise,0.)
    if weight.sum()<=0: raise ValueError('no_source')
    measured=Y[win]@weight/weight.sum()
    # Retain the mismatch as a diagnostic, including clipped values.
    return expected+np.clip(measured-expected,-4.,4.),measured-expected


def measure(row,sha,h,t,y,e,dq,orbit):
    if h['EXPFLAG'] not in ('NORMAL','INDETERMINATE'):
        raise ValueError('exposure_flag_'+str(h['EXPFLAG']))
    count=len(t)
    # GRISM256 CRPIX2=153. The y offset at the end of the scan is in arcsec.
    # The trace in the chosen G141 band is a few detector rows above the
    # direct source. This 3 pixel offset was fixed on visit 02.
    direction=1 if h['POSTARG2']>0 else -1
    end=152.+h['POSTARG2']/.121+3.
    length=abs(h['SCAN_LEN'])/.121
    start=end-direction*length
    image=[]
    center=[]
    dq_stats=[]
    time_shift=(h['EXPSTART']-(51544.5+(float(row['approx_bjd_minus_2451545'])
           -(69.184+float(row['tdb_minus_tt_s'])+float(row['geocentric_light_s'])
             +float(row['duration_s'])/2)/DAY)))*DAY
    # Use MAST midpoint as the time grid. The small header versus archive
    # difference is reported. Discarding the first short read moves the mean.
    base=(float(orbit['bjd_tdb_minus_2451545'])+time_shift/DAY)
    for i in range(2,count):
        dt=t[i]-t[i-1]
        middle=(t[i]+t[i-1])/2
        f=middle/t[-1]
        expected=start+(end-start)*f
        half=length*dt/(2*t[-1])
        delta,flag,cr=repair(y[i]-y[i-1],dq[i]|dq[i-1])
        measured,displacement=locate(delta,expected,half)
        values={}; background=0.
        for name,cols in BANDS.items():
            val,bg,weight=stripe(delta,measured,half+6,cols)
            values[name+'_e']=val
            if name=='center':
                background=bg
                st=(weight>0)[:,None]&(np.arange(266)[None,:]>=112)&(np.arange(266)[None,:]<172)
                dq_stats.append((int(st.sum()),int(flag[st].sum()),int(cr[st].sum()),
                                 int(((dq[i][st]&256)!=0).sum())))
        center.append(displacement)
        image.append(dict(kic=row['kic'],visit=row['visit'],dataset=row['dataset'],
                 read=i,mid_exposure_s=middle,integration_s=dt,trace_y=measured,
                 trace_offset=displacement,background_e=background,**values))
    dcounts=np.sum(dq_stats,axis=0)
    cumulative,_,_=repair(y[-1]-y[1],dq[-1]|dq[1])
    whole,_,_=stripe(cumulative,(start+end)/2+np.median(center),length/2+5.,BANDS['center'])
    usable=t[-1]-t[1]
    vals={label+'_rate':sum(r[label+'_e'] for r in image)/usable for label in BANDS}
    if min(vals.values())<=0 or whole<=0: raise ValueError('nonpositive_aperture')
    weights=vec(image,'center_e')
    center_delay=np.average(vec(image,'mid_exposure_s'),weights=weights)-t[-1]/2.
    return dict(kic=row['kic'],visit=row['visit'],dataset=row['dataset'],sha256=sha,
          orbit=row['orbit_group'],direction=direction,flag=h['EXPFLAG'],cal_ver=h['CAL_VER'],
          bjd_tdb_minus_2451545=base+t[1]/(2.*DAY),header_minus_mast_s=time_shift,
          spacecraft_s=orbit['spacecraft_s'],usable_s=usable,photon_minus_fullmid_s=center_delay,
          **vals,cumulative_rate=whole/usable,trace_shift_pix=np.median(center),
          max_trace_shift_pix=np.max(abs(np.array(center))),pixel_samples=int(dcounts[0]),
          replaced=int(dcounts[1]),cosmic_candidates=int(dcounts[2]),
          saturated_samples=int(dcounts[3]),background_rate=sum(v['background_e'] for v in image)/usable),image


def run(visit):
    source=VECTORS if VECTORS.exists() else FOLDER/('orbit'+visit+'.csv')
    orbit={r['dataset']:r for r in read(source)}
    keep=[];reads=[];reject=[]
    for r,d,h,t,y,e,q in scans(visit):
        try: entry,rows=measure(r,d,h,t,y,e,q,orbit[r['dataset']])
        except ValueError as exc:
            reject.append(dict(visit=visit,dataset=r['dataset'],reason=str(exc)))
            continue
        keep.append(entry);reads.extend(rows)
    if not keep: raise ValueError('empty scan sequence '+str(reject[:2]))
    print(visit,'accepted',len(keep),'rejected',len(reject),'digest records',len(set(r['sha256'] for r in keep)))
    for label in ('center_rate','cumulative_rate','wide_rate','max_trace_shift_pix','photon_minus_fullmid_s','header_minus_mast_s'):
        x=vec(keep,label)
        print(label,np.round(np.quantile(x,[0,.1,.5,.9,1]),5))
    write(FOLDER/('flux'+visit+'.csv'),keep)
    write(FOLDER/('reads'+visit+'.csv'),reads)
    if reject: write(FOLDER/('rejects'+visit+'.csv'),reject)
    else: (FOLDER/('rejects'+visit+'.csv')).write_text('visit,dataset,reason\n')


def assemble():
    rows=[r for v in VALID for r in read(FOLDER/('flux'+v+'.csv'))]
    lost=[r for v in VALID for r in read(FOLDER/('rejects'+v+'.csv'))]
    if len({r['dataset'] for r in rows+lost})!=len(rows)+len(lost) or len(rows)+len(lost)!=374:
        raise ValueError('incomplete visit accounting')
    write(EVENTS,rows)
    write(READS,[r for v in VALID for r in read(FOLDER/('reads'+v+'.csv'))])
    rejectfile=OBS/'hst_exclusions.csv'
    if lost: write(rejectfile,lost)
    else: rejectfile.write_text('visit,dataset,reason\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=VALID+('all','assemble'))
    args=p.parse_args()
    if args.step in VALID: run(args.step)
    elif args.step=='assemble': assemble()
    else:
        for v in VALID: run(v)
        assemble()
