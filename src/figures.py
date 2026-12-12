"""Standalone PDF figures from measured or explicitly labeled simulation tables."""
from pathlib import Path
import csv
import math
import statistics as stat
import reportlab
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'paper'
FO=Path(reportlab.__file__).parent/'fonts'
for name,font in [('Body','Vera.ttf'),('Bold','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FO/font)))
INK='#132936'
GRAY='#415663'
LIGHT='#d8e0e3'
TEAL='#006b79'
RUST='#b84826'
BLUE='#385295'


def table(n):
    with (ROOT/n).open() as f: return list(csv.DictReader(f))


def fig(name,h):
    DEST.mkdir(exist_ok=True)
    c=canvas.Canvas(str(DEST/(name+'.pdf')),pagesize=(500,h),invariant=1,pageCompression=1,
                    initialFontName='Body')
    c.setTitle(name.replace('_',' '))
    c.setAuthor('')
    c.setLineCap(1)
    return c


def label(c,x,y,s,sz=9,col=INK,align='left',bold=False):
    c.setFillColor(HexColor(col))
    c.setFont('Bold' if bold else 'Body',sz)
    fn={'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align]
    fn(x,y,str(s))


def line(c,x,y,u,v,col=INK,w=.7,dot=False):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.setDash([3,3] if dot else [])
    c.line(x,y,u,v)


def point(c,x,y,col=TEAL,r=2.6,diamond=False):
    c.setFillColor(HexColor(col))
    if not diamond: c.circle(x,y,r,fill=1,stroke=0)
    else:
        p=c.beginPath()
        p.moveTo(x,y+r*1.22)
        p.lineTo(x-r*1.22,y)
        p.lineTo(x,y-r*1.22)
        p.lineTo(x+r*1.22,y)
        p.close()
        c.drawPath(p,fill=1,stroke=0)


def ticks(c,positions,base,top):
    for x,num in positions:
        line(c,x,base,x,top,LIGHT if num else GRAY,.56)
        label(c,x,base-12,str(num).replace('-','−'),8.5,GRAY,'center')
    line(c,positions[0][0],base,positions[-1][0],base,GRAY,.75)


def geometry():
    c=fig('geometry',221)
    g={r['kic']:r for r in table('data/design/geometry.csv')}
    pairs=table('data/design/pairs.csv')
    label(c,5,206,'a   Gaia DR3 distance (kpc)',10,bold=True)
    label(c,258,206,'b   Far minus near after 10 yr (ms)',10,bold=True)
    x=lambda d:33+197*d/2.1
    y=lambda a:263+(a+40.)*2.85
    ticks(c,[(x(v),v) for v in (0,.5,1,1.5,2)],37,178)
    ticks(c,[(y(v),v) for v in (-40,-20,0,20,40)],37,178)
    line(c,x(.75),37,x(.75),178,GRAY,.65,True)
    for r in pairs:
        z=179-19.8*(int(r['pair'])-.5)
        label(c,18,z-3,r['pair'],9,INK,'right',True)
        a,b=g[r['near']],g[r['far']]
        line(c,x(float(a['d50'])),z,x(float(b['d50'])),z,GRAY,.9)
        for j,p in enumerate((a,b)):
            col=RUST if j else TEAL
            line(c,x(float(p['d16'])),z,x(float(p['d84'])),z,col,2.1)
            point(c,x(float(p['d50'])),z,col,2.8,diamond=bool(j))
        for j,k in enumerate(('gal','shk')):
            val=(float(b[k])-float(a[k]))*16.60952587673
            col=RUST if j else TEAL
            off=z+(2.2 if not j else -2.2)
            line(c,y(0),off,y(val),off,col,1.6)
            point(c,y(val),off,col,2.5,diamond=bool(j))
    for x0,txt,col,di in [(35,'Near',TEAL,False),(114,'Far',RUST,True),
                          (276,'Galactic field',TEAL,False),(390,'Proper motion',RUST,True)]:
        point(c,x0,193,col,2.5,di)
        label(c,x0+8,190,txt,8.5,col)
    label(c,5,6,'Pair order is fixed by the DR2 selection. The dashed line marks the original 0.75 kpc cut.',8.4,GRAY)
    c.save()


def hst():
    data=[r for r in table('simulations/hst_profile.csv') if r['knots']=='20']
    c=fig('hst_sensitivity',180)
    label(c,6,163,'Timing uncertainty (s)',10,bold=True)
    x=lambda t:48+(t+48)*441/96
    ymin=.05
    ymax=math.ceil(10*max(float(r[k]) for k in ('orbit_s','baseline_s') for r in data))/10
    y=lambda t:34+(t-ymin)*106/(ymax-ymin)
    for i in range(1,6):
        v=.4*i
        if v>=ymax: continue
        if v<=ymin:continue
        line(c,48,y(v),489,y(v),LIGHT,.55)
        label(c,41,y(v)-3,f'{v:.2f}',8.6,GRAY,'right')
    for t in [-48,-24,0,24,48]:
        label(c,x(t),22,str(t).replace('-','−'),8.3,GRAY,'center')
        line(c,x(t),34,x(t),31,GRAY)
    line(c,48,34,489,34,GRAY)
    label(c,264,5,'Visit phase relative to centered placement (min)',9,INK,'center')
    for key,col,lg,dash in [('baseline_s',TEAL,'One baseline',False),('orbit_s',RUST,'Orbit offsets',True)]:
        p=c.beginPath()
        for j,r in enumerate(data):
            xx=x(float(r['phase_s'])/60)
            yy=y(float(r[key]))
            (p.lineTo if j else p.moveTo)(xx,yy)
        c.setLineWidth(1.6)
        c.setDash([4,1.7] if dash else [])
        c.setStrokeColor(HexColor(col))
        c.drawPath(p)
    line(c,48,y(.1),489,y(.1),BLUE,.8,True)
    label(c,53,y(.1)+4,'0.10 s benchmark',8.3,BLUE)
    for left,s,col,di in [(228,'One baseline',TEAL,False),(365,'Orbit offsets',RUST,True)]:
        line(c,left,166,left+21,166,col,1.6,di)
        label(c,left+27,163,s,8.8,col)
    c.save()


def timings():
    rows=table('data/observations/matched.csv')
    c=fig('timing_checks',253)
    label(c,3,237,'Window means relative to the catalog ephemeris (s)',10,bold=True)
    for x0,s,col,di in [(339,'Primary',TEAL,False),(419,'Secondary',RUST,True)]:
        point(c,x0,240,col,2.5,di)
        label(c,x0+8,237,s,8.6,col)
    for i,k in enumerate(['3241619','9837578']):
        r=[a for a in rows if a['kic']==k]
        xc=lambda t:49+(t-2009.)*438/16.
        base=143-i*104
        vals=[float(a['a_s'])+j*float(a['sa_s']) for a in r for j in (-1,1)]
        lo,hi=min(vals),max(vals)
        step=next(x for x in [1,2,5,10,20,25,50,100,150,200,250,500,1000,2000,5000] if (hi-lo)/x<4)
        low=step*math.floor(lo/step)
        high=step*math.ceil(hi/step)
        yc=lambda y:base+(y-low)*68/(high-low)
        for v in range(low,high+1,step):
            line(c,49,yc(v),487,yc(v),LIGHT,.55)
            label(c,42,yc(v)-3,str(v).replace('-','−'),8,GRAY,'right')
        for dt in [2009,2013,2017,2021,2025]:
            if i: label(c,xc(dt),base-15,dt,8.2,GRAY,'center')
        label(c,49,base+77,'KIC '+k+('   /   starspot variability' if i==0 else '   /   Kepler-35'),9.4,INK,bold=True)
        for a in r:
            xx=xc(2009.+float(a['bkjd'])/365.25)
            v=float(a['a_s']);s=float(a['sa_s'])
            color=TEAL if a['kind']=='P' else RUST
            line(c,xx,yc(max(v-s,low)),xx,yc(min(v+s,high)),color,.65)
            point(c,xx,yc(v),color,2.1,a['kind']=='S')
    label(c,267,5,'Year (approximate, TDB)',8.7,GRAY,'center')
    c.save()


def allocate():
    data=[r for r in table('results/schedule_search.csv') if r['mode']=='sky' and float(r['provider_error_s'])==1.]
    s=next(r for r in table('results/schedules.csv') if r['mode']=='sky' and float(r['error_s'])==1.)
    points=[r for r in data if r['count']=='1']
    all4=sorted(float(r['sigma']) for r in data if r['count']=='4')
    c=fig('schedule',176)
    for j,(title,series,start) in enumerate([('a   One extra campaign',[float(r['sigma']) for r in points],5),
                                             ('b   Four campaigns, equal time',all4,257)]):
        label(c,start,161,title,9.8,INK,bold=True)
        left=start+39
        x=lambda i:left+186*i/(len(series)-1)
        lo,hi=min(series),max(series)
        y=lambda a:39+87*(a-lo)/max(hi-lo,1.e-12)
        for pos in [lo,(lo+hi)*.5,hi]:
            line(c,left,y(pos),left+186,y(pos),LIGHT,.55)
            label(c,left-5,y(pos)-3,f'{pos:.1f}',8.1,GRAY,'right')
        for i in range(1,len(series)):
            line(c,x(i-1),y(series[i-1]),x(i),y(series[i]),TEAL,1.45)
        if j==0:
            for i,v in enumerate(series):
                point(c,x(i),y(v),TEAL,2.15)
                if i in (0,3,6,9): label(c,x(i),23,points[i]['years'],8.2,GRAY,'center')
            label(c,left+93,5,'Campaign year',8.5,INK,'center')
        else:
            val=float(s['uniform_sigma'])
            i=min(range(len(series)),key=lambda k:abs(series[k]-val))
            line(c,left,y(val),left+186,y(val),RUST,.65,True)
            point(c,x(i),y(val),RUST,2.8,True)
            label(c,left+181,138,'Diamond = uniform spacing',8.2,RUST,'right')
            for i in (0,69,139,209):label(c,x(i),23,i+1,8.2,GRAY,'center')
            label(c,left+93,5,'Rank by forecast uncertainty',8.5,INK,'center')
    c.save()


if __name__=='__main__':
    import sys
    geometry()
    hst()
    if '--design' not in sys.argv:
        timings()
        allocate()
