"""Add the observer's geocentric displacement using NASA/JPL Horizons vectors.

Use the ICRF geometric state of Hubble (-48) relative to Earth (399). Requests
are made sequentially. The tabulated epochs are TDB, not reception UTC.
"""
import argparse
from datetime import datetime
import csv
from urllib.parse import urlencode
from urllib.request import urlopen
import numpy as np
from scipy.interpolate import CubicSpline
from catalog import WORK,read,write,xyz
from field import DAY,vec
from physical import C
from go17505 import FOLLOW
from hst_sampling import CADENCE,ORIGIN
from hst_ima import FOLDER,VALID

DATES={'01':('2025-02-19 22:00','2025-02-20 10:50'),
       '02':('2026-02-17 17:00','2026-02-18 04:00'),
       '03':('2025-03-22 21:00','2025-03-23 10:00'),
       '05':('2025-03-27 03:20','2025-03-27 17:50')}
VECTORS=FOLLOW/'hst_orbit.csv'


def request(visit):
    start,stop=DATES[visit]
    args=dict(COMMAND='-48',OBJ_DATA='NO',MAKE_EPHEM='YES',EPHEM_TYPE='VECTORS',
         CENTER='500@399',START_TIME=start,STOP_TIME=stop,STEP_SIZE='5 m',
         REF_PLANE='FRAME',OUT_UNITS='KM-S',VEC_TABLE='1',VEC_LABELS='NO',
         CSV_FORMAT='YES',VEC_CORR='NONE',TIME_TYPE='TDB')
    return 'https://ssd.jpl.nasa.gov/api/horizons.api?format=text&'+urlencode(
        {k:"'"+v+"'" for k,v in args.items()})


def vectors(visit,fetch=False):
    path=FOLDER/f'jpl{visit}.txt'
    if fetch and not path.exists():
        FOLDER.mkdir(exist_ok=True,parents=True)
        with urlopen(request(visit),timeout=180) as f: src=f.read().decode('ascii')
        if not all(t in src for t in ['(-48)','Earth (399)','ICRF','KM-S','GEOMETRIC','$$SOE','$$EOE']):
            raise ValueError('inspect Horizons response')
        path.write_text(src)
    data=[line.strip() for line in path.read_text().splitlines() if line.strip().startswith('24')]
    rows=[v for v in csv.reader(data) if len(v)>=5]
    arr=np.array([[float(r[i]) for i in (0,2,3,4)] for r in rows])
    jd=arr[:,0]
    if np.any(abs(np.diff(jd)*DAY-300)>.001) or len(jd)<125:
        raise ValueError('incomplete state vectors '+visit)
    rr=np.linalg.norm(arr[:,1:],axis=1)
    if not 6500<rr.min()<rr.max()<7200: raise ValueError('HST altitude')
    return jd,arr[:,1:]


def offsets(visit,fetch=False):
    stars={r['kic']:r for r in read(FOLLOW/'go17505_gaia.csv')}
    jd,x=vectors(visit,fetch)
    grid=(jd-jd[0])*DAY
    f=CubicSpline(grid,x,extrapolate=False)
    # Decimate to ten-minute spacing and check the intervening five-minute
    # positions. This is a diagnostic, not the accuracy of the ephemeris.
    coarse=CubicSpline(grid[::2],x[::2],extrapolate=False)
    err=np.max(np.linalg.norm(coarse(grid[3:-3:2])-x[3:-3:2],axis=1))*1.e3/C
    out=[]
    for r in read(CADENCE):
        if r['visit']!=visit: continue
        star=stars[r['kic']]
        t=datetime.fromisoformat(r['utc_start'])
        epoch=(t-ORIGIN).total_seconds()+float(r['duration_s'])/2.+69.184+float(r['tdb_minus_tt_s'])
        sec=epoch-(jd[0]-2451545.)*DAY
        yrs=epoch/(DAY*365.25)-16.
        dec=float(star['dec'])
        n=xyz(float(star['ra'])+yrs*float(star['pmra'])/3600000/np.cos(np.deg2rad(dec)),
              dec+yrs*float(star['pmdec'])/3600000)[0]
        mid=f(sec)
        if not np.isfinite(mid).all(): raise ValueError('observation outside vector grid')
        delta=float(mid@n)*1.e3/C
        rate=float(f(sec,1)@n)*1.e3/C
        if abs(delta)>.024 or abs(rate)>3.e-5: raise ValueError('unexpected satellite motion')
        out.append(dict(visit=visit,dataset=r['dataset'],spacecraft_s=delta,
                 satellite_v_over_c=rate,bjd_tdb_minus_2451545=float(r['approx_bjd_minus_2451545'])+delta/DAY))
    print('visit',visit,len(out),'max HST light seconds',np.max(abs(vec(out,'spacecraft_s'))),
          'max decimation discrepancy in seconds',err)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--visit',choices=VALID)
    args=parser.parse_args()
    if args.visit:
        write(FOLDER/('orbit'+args.visit+'.csv'),offsets(args.visit,args.fetch))
    else:
        write(VECTORS,[r for v in VALID for r in offsets(v,args.fetch)])
