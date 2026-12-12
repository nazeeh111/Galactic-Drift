"""Reduce public 11 by 11 TESScut files at the four frozen Hubble targets.

Use --extract only after the Kepler predictions have been fixed. The full image
stacks stay under work/. The release includes flux statistics *only* for
windows at predicted events and enough timing metadata to audit the shifts.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from io import BytesIO
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile
import argparse,csv,hashlib
import numpy as np
from scipy.interpolate import CubicSpline,CubicHermiteSpline
from field import OBS,OUT,vec,xyz
from catalog import WORK,read,write
from physical import C,DAY
from tables import _header
from hst_sampling import Time,AU
from tess_reference import STARS,FORECAST,FOLLOW

DIR=WORK/'ffi'
PRODUCTS=FOLLOW/'ffi_products.csv'
DATA=OBS/'ffi_samples.csv'
EVENTS=OBS/'ffi_index.csv'
CHECK=OUT/'ffi_orbit.csv'
GEOM={r['kic']:r for r in read(FOLLOW/'go17505_gaia.csv')}
SEASONS={14:('2019-07-17','2019-09-12'),40:('2021-06-24','2021-08-22'),
    54:('2022-07-08','2022-09-03'),74:('2024-01-02','2024-02-28'),81:('2024-07-14','2024-09-07')}


def url(k):
    g=GEOM[k]
    p=dict(ra=str(round(float(g['ra']),6)),dec=str(round(float(g['dec']),6)),
           y=11,x=11,units='px',sector='All')
    return 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(p)


def ephemeris_url(first):
    a,b=SEASONS[first]
    params=dict(COMMAND='-95',OBJ_DATA='NO',MAKE_EPHEM='YES',EPHEM_TYPE='VECTORS',
        CENTER='500@399',START_TIME=a,STOP_TIME=b,STEP_SIZE='2 h',REF_PLANE='FRAME',
        OUT_UNITS='KM-S',VEC_TABLE='2',VEC_LABELS='NO',CSV_FORMAT='YES',
        VEC_CORR='NONE',TIME_TYPE='TDB')
    return 'https://ssd.jpl.nasa.gov/api/horizons.api?format=text&'+urlencode(
        {k:"'"+v+"'" for k,v in params.items()})


def fetch():
    DIR.mkdir(exist_ok=True,parents=True)
    for k in STARS:
        dest=DIR/(k+'.zip')
        if dest.exists():continue
        with urlopen(url(k),timeout=600) as f: content=f.read()
        if not content.startswith(b'PK'):raise ValueError('not a TESScut download')
        dest.write_bytes(content)
    for first in SEASONS:
        dest=DIR/f'jpl{first}.txt'
        if dest.exists():continue
        with urlopen(ephemeris_url(first),timeout=180) as f: info=f.read().decode('ascii')
        if not all(t in info for t in ['(-95)','Earth (399)','ICRF','KM-S','GEOMETRIC','$$SOE','$$EOE']):
            raise ValueError('unexpected ephemeris')
        dest.write_text('$$SOE'+info.split('$$SOE')[1].split('$$EOE')[0]+'$$EOE\n')


@lru_cache()
def observer(first,library):
    rows=[r for r in csv.reader((DIR/f'jpl{first}.txt').read_text().splitlines())
          if len(r)>=8 and r[0].strip().startswith('24')]
    tab=np.array([[float(r[j]) for j in (0,2,3,4,5,6,7)] for r in rows])
    if not 600<len(tab)<750 or max(abs(np.diff(tab[:,0])*DAY-7200))>.001:
        raise ValueError('missing TESS vectors')
    r=tab[:,1:4]
    v=tab[:,4:]
    radius=np.linalg.norm(r,axis=1)
    if not 50000<radius.min()<radius.max()<500000 or np.max(np.linalg.norm(v,axis=1))>5.:
        raise ValueError('observer not in the expected TESS orbit')
    # Work in BTJD minus the barycentric correction, on the TDB scale.
    u=tab[:,0]-2457000.
    sat=CubicHermiteSpline(u,r,v*DAY,extrapolate=False)
    coarse=CubicHermiteSpline(u[::2],r[::2],v[::2]*DAY,extrapolate=False)
    check=np.max(np.linalg.norm(coarse(u[1::2])-r[1::2],axis=1))*1000./C
    erfa=Time(library)
    every=3
    nodes=u[::every]
    earth=np.array([erfa.position(2457000.,float(t)) for t in nodes])
    obs=CubicSpline(nodes,earth,extrapolate=False)
    g=CubicSpline(nodes[::2],earth[::2],extrapolate=False)
    ix=np.arange(3,len(nodes)-3,2)
    geotest=np.max(np.linalg.norm(g(nodes[ix])-earth[ix],axis=1))*AU/C
    text='\n'.join(','.join(v.hex() for v in row) for row in tab)
    meta=dict(first_sector=first,n_vectors=len(tab),min_radius_km=min(radius),max_radius_km=max(radius),
           coarse_satellite_err_s=check,coarse_earth_err_s=geotest,
           sha256=hashlib.sha256(text.encode()).hexdigest(),url=ephemeris_url(first))
    if check>.2 or geotest>.001:raise ValueError('unexpected interpolation error')
    return sat,obs,meta


def timing(k,t,dt,sector,library):
    first=next(f for f in SEASONS if sector in (f,f+1))
    sat,earth,meta=observer(first,library)
    true=t-dt
    star=GEOM[k]
    years=(true+5455.)/365.25-16.
    dec=float(star['dec'])
    n=xyz(float(star['ra'])+years*float(star['pmra'])/(3.6e6*np.cos(np.deg2rad(dec))),
          dec+years*float(star['pmdec'])/3.6e6)
    at=(earth(true)*n).sum(axis=1)*AU/C
    orbit=(sat(true)*n).sum(axis=1)*1000./C
    change=at+orbit-dt*DAY
    if not np.all(np.isfinite(change)) or max(abs(change))>125.:
        raise ValueError(('unexpected time correction',sector,k,np.nanmax(abs(change))))
    return true+(at+orbit)/DAY,change,orbit,meta


def unpack(blob):
    f=BytesIO(blob)
    p=_header(f); h=_header(f)
    if not (p['NAXIS']==0 and h['XTENSION']=='BINTABLE' and h['TIMESYS']=='TDB'
            and h['TIMEREF']=='SOLARSYSTEM' and h['BJDREFI']==2457000
            and h['BJDREFF']==0. and h['TIMEPIXR']==.5):
        raise ValueError('check time standard')
    layout=[('TIME','D','>f8'),('TIMECORR','E','>f4'),('CADENCENO','J','>i4'),
          ('RAW_CNTS','121J','>i4'),('FLUX','121E','>f4'),('FLUX_ERR','121E','>f4'),
          ('FLUX_BKG','121E','>f4'),('FLUX_BKG_ERR','121E','>f4'),('QUALITY','J','>i4'),
          ('POS_CORR1','E','>f4'),('POS_CORR2','E','>f4')]
    fields=[]
    for j,(field,form,typ) in enumerate(layout,1):
        if h['TTYPE'+str(j)]!=field or h['TFORM'+str(j)]!=form:raise ValueError(('field',j,form))
        if h.get(f'TSCAL{j}',1)!=1 or h.get(f'TZERO{j}',0)!=0:raise ValueError('scaled fields')
        fields.append((field,typ,(11,11)) if form.startswith('121') else (field,typ))
    if h['TFIELDS']!=12 or h['TTYPE12']!='FFI_FILE' or not h['TFORM12'].endswith('A'):
        raise ValueError('FFI IDs missing')
    fields.append(('FFI_FILE','S'+h['TFORM12'][:-1]))
    dtype=np.dtype(fields)
    if dtype.itemsize!=h['NAXIS1']:raise ValueError('table width')
    return p,h,np.frombuffer(blob,dtype=dtype,count=h['NAXIS2'],offset=f.tell())


def sector_photometry(k,name,blob,preds,library):
    p,h,a=unpack(blob)
    sec=int(p['SECTOR'])
    cadence=int(round(h['TIMEDEL']*DAY))
    if cadence not in (200,600,1800) or abs(h['FRAMETIM']*h['NUM_FRM']-cadence)>.05:
        raise ValueError('unknown cadence')
    valid_time=(a['QUALITY']==0)&np.isfinite(a['TIME'])&np.isfinite(a['TIMECORR'])
    # TESS science pixels occupy physical columns 45..2092 and rows
    # 1..2048. Some public products contain finite values on the readout
    # and smear strips. Require the full 5x5 comparison aperture and mask
    # the outer sky strip separately. Never use collateral pixels as sky.
    y,x=np.mgrid[-5:6,-5:6]
    outer=np.maximum(abs(y),abs(x))
    if h['1CRP5P']!=1. or h['2CRP5P']!=1.:raise ValueError('physical pixel reference')
    col=x+5+int(h['1CRV5P'])
    row=y+5+int(h['2CRV5P'])
    science=(col>=45)&(col<=2092)&(row>=1)&(row<=2048)
    sky_mask=science&(outer>=4)
    detector_ok=science[outer<=2].all() and sky_mask.sum()>=24
    used=(outer<=2)|sky_mask
    usable=valid_time&np.isfinite(a['FLUX'][:,used]).all(axis=1)&detector_ok
    if not sum(valid_time):raise ValueError('no quality zero exposure times')
    missing=not np.any(usable)
    # A returned cutout can just graze a detector. Keep its timing and
    # opportunity ledger but fit no eclipses when the aperture is absent.
    if missing and detector_ok:raise ValueError('no valid science pixels')
    subset=a[valid_time if missing else usable]
    t,change,orb,meta=timing(k,subset['TIME'].astype(float),subset['TIMECORR'].astype(float),sec,library)
    if min(np.diff(t))<.0015:raise ValueError('nonmonotone time')
    # The uncorrected clock should be nearly regular. This measures
    # quantization/cadence variation and cannot reveal an absolute step.
    tick=(subset['TIME'].astype(float)-subset['TIMECORR'].astype(float))*DAY
    step=np.diff(tick)
    irregular=step-np.rint(step/cadence)*cadence
    image=subset['FLUX'].astype(float)
    if missing:
        image=np.zeros_like(image)  # no event samples will be emitted for this CCD
    background=np.median(image[:,sky_mask],axis=1) if not missing else np.zeros(len(t))
    sky=background[:,None,None]
    signal=image-sky
    rates={b:np.sum(signal[:,outer<=b],axis=1) for b in (0,1,2)}
    errors=np.sqrt(np.sum(subset['FLUX_ERR'][:,outer<=1].astype(float)**2,axis=1))
    # Detector signal location in the difference of out- and in-eclipse
    # median images. This is a blend diagnostic, not sky astrometry.
    wcs=np.linalg.norm(xyz(GEOM[k]['ra'],GEOM[k]['dec'])-xyz(h['1CRVL5'],h['2CRVL5']))*206264.806
    if wcs>32.:raise ValueError('check extraction center')
    product=dict(kic=k,sector=sec,camera=int(p['CAMERA']),ccd=int(p['CCD']),member=name,
             status='detector_edge' if missing else 'usable',n_sky=int(sky_mask.sum()),column=h['1CRV5P'],row=h['2CRV5P'],
             n_time=int(sum(valid_time)),
             cadence_s=cadence,n_total=len(a),n_zero_and_finite=int(sum(usable)),release=p.get('DATA_REL',''),
             first_btjd=min(t),last_btjd=max(t),min_adjust_s=min(change),max_adjust_s=max(change),
             max_spacecraft_s=max(abs(orb)),q95_abs_cadence_error_s=np.quantile(abs(irregular),.95),
             center_arcsec=wcs,sha256=hashlib.sha256(blob).hexdigest(),url=url(k))
    events=[];records=[]
    for rec in preds:
        u=float(rec['bjd_tdb'])-2457000.
        w=float(rec['nominal_width_days'])
        if not np.nanmin(a['TIME'])<=u<=np.nanmax(a['TIME']):continue
        base=dict(kic=k,sector=sec,kind=rec['kind'],cycle=rec['cycle'])
        select=np.where(abs(t-u)<1.35*w)[0]
        inner=abs(t-u)<.18*w
        out=(abs(t-u)>.85*w)&(abs(t-u)<1.35*w)
        delta=offset=peak=peakoffset=''
        if missing:
            select=np.array([],dtype=int)
            inner[:]=False
            out[:]=False
        if sum(inner)>=2 and sum(out)>=3:
            im=np.median(signal[out],axis=0)-np.median(signal[inner],axis=0)
            z=np.maximum(0.,im)*(outer<=2)
            if z.sum()>0:
                offset=np.hypot(np.sum(x*z),np.sum(y*z))/z.sum()
                peak=np.max(im)
                peakoffset=np.hypot(x,y).ravel()[np.argmax(im)]
                delta=np.sum(im[outer<=1])
        events.append(dict(**base,status=product['status'],n=len(select),n_in=int(sum(inner)),n_side=int(sum(out)),
            cadence_s=cadence,deficit_rate=delta,centroid_pixels=offset,peak_pixels=peakoffset,
            peak_rate=peak,nearest_gap_s=np.min(abs(t-u))*DAY))
        for j in select:
            a1=subset[j]
            records.append(dict(**base,ffi=a1['FFI_FILE'].decode('ascii').strip(),
                btjd=t[j],delivered_btjd=a1['TIME'].item(),change_s=change[j],satellite_s=orb[j],
                dt_s=(t[j]-u)*DAY,background=background[j],center=rates[0][j],
                aperture=rates[1][j],wide=rates[2][j],err=errors[j]))
    return product,events,records,meta


def extract(library,selected=None):
    output=[];index=[];samples=[];orbits={}
    allpred=read(FORECAST)
    for k in STARS if not selected else [selected]:
        preds=[q for q in allpred if q['kic']==k]
        with ZipFile(DIR/(k+'.zip')) as archive:
            for name in sorted(archive.namelist()):
                if not name.endswith('.fits'):continue
                if archive.getinfo(name).file_size>100_000_000:raise ValueError('unexpected image size')
                row,events,records,meta=sector_photometry(k,name,archive.read(name),preds,library)
                output.append(row)
                index.extend(events)
                samples.extend(records)
                orbits[meta['first_sector']]=meta
                print(k,row['sector'],row['n_zero_and_finite'],len(events),len(records),
                      round(row['min_adjust_s'],2),round(row['max_adjust_s'],2),flush=True)
    if len({(a['kic'],a['sector']) for a in output})!=len(output):raise ValueError('duplicate observation')
    for path,records in [(PRODUCTS,output),(EVENTS,index),(DATA,samples),(CHECK,[orbits[k] for k in sorted(orbits)])]:
        target=DIR/(selected+'_'+path.name) if selected else path
        if path==PRODUCTS and target.exists():
            fields=('kic','sector','camera','ccd','member','cadence_s','n_total','n_zero_and_finite','release')
            if [tuple(r[a] for a in fields) for r in read(target)]!=[tuple(str(r[a]) for a in fields) for r in records]:
                raise ValueError('product selection changed')
            # The serving tool may update creation headers. Require the
            # scientific reduction to be identical before accepting a reissue.
            if [r['sha256'] for r in read(target)]!=[r['sha256'] for r in records]:
                print('New FITS bytes. Keeping original identifiers and comparing the derived data.')
                write(DIR/'candidate_products.csv',records)
                continue
        if path in (CHECK,DATA,EVENTS) and target.exists() and not selected:
            candidate=DIR/('candidate_'+target.name)
            write(candidate,records)
            if candidate.read_bytes()!=target.read_bytes():
                raise ValueError('derived archive changed: '+target.name)
        else:write(target,records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--extract',action='store_true')
    parser.add_argument('--kic',choices=sorted(STARS))
    parser.add_argument('--erfa',default='work/libdrifttime.dylib')
    args=parser.parse_args()
    if args.fetch: fetch()
    if args.extract: extract(args.erfa,args.kic)
