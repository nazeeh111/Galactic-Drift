"""G141 photometry, direction checks and the optical prediction for each visit."""
from bisect import bisect_left
import statistics as stats
from figures import fig,table,label,point,line,GRAY,INK,BLUE,TEAL,RUST,LIGHT
import math


def build():
    rates=table('data/observations/hst_photometry.csv')
    estimates=table('results/go17505_ephemerides.csv')
    thresholds=table('data/followup/go17505_design.csv')
    depths={a['kic']:float(a['pdepth']) for a in table('data/followup/go17505_metadata.csv')}
    shape=table('data/followup/hst_templates.csv')
    t=[float(r['phase']) for r in shape]
    c=fig('scans',295)
    label(c,3,281,'Relative count rate',10,bold=True)
    line(c,138,284,156,284,BLUE,1.1,True)
    label(c,162,281,'Kepler shape',8.8,BLUE)
    for x,col,alt,s in [(261,TEAL,False,'Direction 1'),(369,RUST,True,'Direction 2')]:
        point(c,x,284,col,2.3,alt)
        label(c,x+7,281,s,8.8,col)
    for j,visit in enumerate(('01','02','03','05')):
        r=[a for a in rates if a['visit']==visit]
        kic=r[0]['kic']
        bjd=float(next(x['prediction_bjd'] for x in estimates
             if x['visit']==visit and x['kind']=='P' and x['method']=='a'))-2451545.
        wid=float(next(x['adopted_width_d'] for x in thresholds
             if x['visit']==visit and x['kind']=='P'))*24.
        dt=[(float(a['bjd_tdb_minus_2451545'])-bjd)*24 for a in r]
        y=[float(a['center_rate']) for a in r]
        baseline=stats.median([b for b,v in zip(y,dt) if abs(v)>.55*wid] or [max(y)])
        vals=[b/baseline for b in y]
        lower=math.floor(10*min(.595,min(vals)-.025))/10.
        upper=math.ceil(10*max(1.04,max(vals)+.02))/10.
        bound=math.ceil(max(7.6,max(map(abs,dt)))+.1)
        left=32+250*(j%2)
        bottom=166-119*(j//2)
        xu=lambda x:left+103.+x*103./bound
        yu=lambda v:bottom+(v-lower)*79/(upper-lower)
        label(c,left,bottom+90,'KIC '+kic,9.3,INK,'left',True)
        label(c,left+206,bottom+90,'Visit '+visit,8.5,GRAY,'right')
        for level in (.6,.8,1.):
            if lower<=level<upper:
                line(c,left,yu(level),left+206,yu(level),LIGHT,.55)
                label(c,left-5,yu(level)-2.8,f'{level:.1f}',8.3,GRAY,'right')
        line(c,xu(0),bottom,xu(0),bottom+79,LIGHT,.7)
        line(c,left,bottom,left+206,bottom,GRAY,.6)
        for hour in (-6,-3,0,3,6):
            line(c,xu(hour),bottom,xu(hour),bottom-2.5,GRAY,.65)
            label(c,xu(hour),bottom-12,str(hour).replace('-','−'),8.2,GRAY,'center')
        f=[float(x['v'+visit]) for x in shape]
        curve=c.beginPath()
        for i in range(321):
            q=(i/160.-1.)*bound
            ix=bisect_left(t,abs(q)/wid)
            v=1.-depths[kic]*(f[ix]/f[0] if ix<len(t) else 0.)
            (curve.moveTo if i==0 else curve.lineTo)(xu(q),yu(v))
        from reportlab.lib.colors import HexColor
        c.setStrokeColor(HexColor(BLUE)); c.setDash([3.2,1.8]); c.setLineWidth(1.)
        c.drawPath(curve)
        for a,sec,v in zip(r,dt,vals):
            b=a['direction']=='-1'
            point(c,xu(sec),yu(v),RUST if b else TEAL,1.5,b)
    label(c,250,7,'Hours from the Kepler primary prediction',9.,INK,'center')
    c.save()


if __name__=='__main__': build()
