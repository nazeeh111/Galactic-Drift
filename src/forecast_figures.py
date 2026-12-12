"""Measure the original arXiv v1 figures as data. No source TeX is executed.

Use --extract with Pillow, pypdf, the original public TeX archive and the
Windemuth tables. Normal use rechecks the released derived measurements.
Do not infer an astrophysical posterior sample from a histogram.
"""
from pathlib import Path
from io import BytesIO
import argparse
import hashlib
import re
import tarfile
import urllib.request
import numpy as np
from catalog import read,write,WORK,ROOT
from physical import contaminants

SOURCE=WORK/'proposal.tar.gz'
URL='https://arxiv.org/src/2112.08231v1'
OUT=ROOT/'results'
FOLDER=ROOT/'data/verification'
BINS=FOLDER/'proposal_histogram.csv'
CAL=FOLDER/'proposal_axis.csv'
SOLAR=OUT/'plotted_solar.csv'
STARS=OUT/'plotted_windemuth.csv'
HIST=OUT/'plotted_posterior.csv'
MAPPING={'Pdeltatc_color2.pdf':'solar','windemuth.pdf':'wind','lctcpost.png':'post'}


def contents():
    # The original compressed tarball has a digest as well. Member hashes
    # remain valid if an archive server recompresses identical content.
    src={}
    digests=[]
    with tarfile.open(SOURCE,'r:gz') as pack:
        for name,label in MAPPING.items():
            member=pack.getmember(name)
            if not member.isfile() or member.size>10**6:raise ValueError('unexpected source')
            buf=pack.extractfile(member).read()
            digests.append(dict(member=name,sha256=hashlib.sha256(buf).hexdigest()))
            src[label]=buf
    target=FOLDER/'proposal_members.csv'
    if target.exists() and read(target)!=digests:raise ValueError('original plot digest changed')
    if not target.exists():write(target,digests)
    return src


def centers(mask):
    ix=np.where(mask)[0]
    return np.array([np.mean(v) for v in np.split(ix,np.where(np.diff(ix)>1)[0]+1) if len(v)])


def raster(buf):
    # Only measure the right-hand histogram of Fig. 3, using the positions
    # of tick marks and strokes in the original 1960 by 660 PNG. No crop,
    # transformation, rendering or histogram data are read from the PDF.
    from PIL import Image
    a=np.asarray(Image.open(BytesIO(buf)))[:,:,:3].astype(float).mean(axis=2)
    if a.shape!=(660,1960):raise ValueError('unrecognized display size')
    values=[]
    calibration=[]
    for threshold in (75,120,165,200):
        ticks=centers(np.sum(a[499:504]<threshold,axis=0)>3)
        ticks=ticks[(ticks>1443)&(ticks<1840)]
        if len(ticks)!=4: raise ValueError('tick readout')
        x0,scale=np.polynomial.polynomial.polyfit([-.6,0.,.6,1.2],ticks,1)
        lines=centers(np.sum(a[82:490]<threshold,axis=0)>107)
        left,d1,d2,right=lines[lines>1400]
        y1,y2=centers(np.sum(a[:,1442:1853]<threshold,axis=1)>285)
        height=float(y2-y1)
        if not(416<height<423 and 163<scale<170):raise ValueError('axis calibration')
        calibration.append(dict(threshold=threshold,x_zero=x0,px_per_s=scale,left=left,right=right,
             baseline_y=y2,dash_left_s=(d1-x0)/scale,dash_right_s=(d2-x0)/scale))
        edges=np.linspace(left,right,21)
        for j,(l,h) in enumerate(zip(edges[:-1],edges[1:])):
            # At each bar, avoid vertical edges and the two dashed lines.
            xx=np.arange(int(np.ceil(l+4)),int(np.floor(h-4))+1)
            xx=xx[(abs(xx-d1)>4)&(abs(xx-d2)>4)]
            if len(xx)<3:raise ValueError('too few pixels')
            tops=[]
            for x in xx:
                occupied=np.flatnonzero(a[85:498,x]<threshold)
                if not len(occupied):continue
                tops.append(85+int(occupied[0]))
            top=np.median(tops)
            if not np.isfinite(top) or top<96:raise ValueError('bar readout')
            # First occupied pixel includes outline thickness. Estimate
            # its contribution from the shared x-axis stroke.
            axis=np.flatnonzero(a[490:498,1444]<threshold)+490
            bottom=float(axis.min()) if len(axis) else y2-1.
            values.append(dict(threshold=threshold,bin=j+1,lo_s=(l-x0)/scale,
                               hi_s=(h-x0)/scale,height_px=max(0.,bottom-top)))
    write(CAL,calibration)
    write(BINS,values)


def histogram():
    b=read(BINS)
    stats=[]
    for row in read(CAL):
        sample=[q for q in b if q['threshold']==row['threshold']]
        if len(sample)!=20:raise ValueError('histogram bins')
        e=np.array([float(q['lo_s']) for q in sample]+[float(sample[-1]['hi_s'])])
        weights=np.array([float(q['height_px']) for q in sample])
        weights/=weights.sum()
        mid=.5*(e[1:]+e[:-1])
        mu=weights@mid
        q16,med,q84=np.interp([.16,.5,.84],np.r_[0.,np.cumsum(weights)],e)
        sd=np.sqrt(weights@((mid-mu)**2+np.diff(e)**2/12.))
        half=.5*(float(row['dash_right_s'])-float(row['dash_left_s']))
        stats.append(dict(threshold=row['threshold'],dash_half_spacing_s=half,histogram_mean_s=mu,
                          histogram_sd_s=sd,q16_s=q16,median_s=med,q84_s=q84,
                          central_half_width_s=(q84-q16)/2.))
        print(row['threshold'],'dash,SD,16:84',np.round([half,sd,q16,q84],5))
    write(HIST,stats)


def stream(buf):
    from pypdf import PdfReader
    pdf=PdfReader(BytesIO(buf))
    if len(pdf.pages)!=1:raise ValueError('figure layout')
    return pdf.pages[0].get_contents().get_data().decode('latin-1')


def paths(buf):
    # Panel coordinates (in PDF points) are fixed by the labelled decade
    # ticks. Exclude the ends that clip outside the plotting rectangle.
    commands=stream(buf)
    out=[]
    for part,key in zip(commands.split('re W n')[1:],
        ('green','quad_spin_s','quad_tide_s','gr_s','tide_s'),strict=True):
        pts=np.array(re.findall(r'^([0-9.-]+) ([0-9.-]+) [ml]$',part.split('\nS\n')[0],re.M),float)
        x,y=pts.T
        logp=2*(x-79.3741078613)/356.6291154297
        logt=-3+6*(y-59.384)/268.144
        use=(y>=59.384)&(y<=327.528)&(logp>-1.e-6)&(logp<=2.)
        valid=np.flatnonzero(use)
        if key=='green':
            benchmark=10**logt[0]
            print('solar panel green',benchmark)
            continue
        xx=logp[use];yy=logt[use]
        fitted=np.polyfit(xx,yy,1)
        lp=np.interp(-1.,yy[::-1],xx[::-1])
        if not np.min(yy)<-1.<np.max(yy):raise ValueError('extrapolated crossover')
        calc=abs(contaminants(10.)[key])
        # Use an in-plot reference at an actual point. Some terms fall
        # outside the displayed range near and above ten days.
        j=valid[np.argmin(abs(logp[valid]-1.))]
        period=10**logp[j]
        formula=abs(contaminants(period)[key])
        out.append(dict(term=key,green_s=benchmark,period_days=period,
             plot_s=10**logt[j],twin_equations_s=formula,plot_over_model=10**logt[j]/formula,
             slope=fitted[0],plot_cross_100ms_days=10**lp,twin_equations_10d_s=calc))
        print(key,'P,plot,model,cross',np.round([period,10**logt[j],formula,10**lp],6))
    write(SOLAR,out)


def scatter(buf):
    from windemuth import parse,DATA
    tables=parse(DATA)
    ids=np.array(sorted(tables[4]))
    periods=np.array([float(tables[4][i]['P']) for i in ids])
    axes=stream(buf)
    # Tick centres are x=86.6800,261.3416,436.0032 at 1,10,100 days.
    # The 10^-10 and 10^5 ticks are separated by 15/17 of the panel.
    green=10**(-10+17*(206.251979-59.384)/275.416)
    series=[]
    for m,term in enumerate(('quad_spin_s','gr_s','tide_s','quad_tide_s')):
        # Matplotlib reuses a marker XObject. Its matrices are successive
        # translations. Preserve even records clipped away by the axes.
        pats=r'1 0 0 1 ([.0-9-]+) ([.0-9-]+) cm /M'+str(m)+r' Do'
        x,y=np.cumsum(np.array(re.findall(pats,axes),float),axis=0).T
        p=10**((x-86.6800215576)*2/349.3232017334)
        t=10**(-10+17*(y-59.384)/275.416)
        delta=abs(periods[:,None]/p-1.)
        idx=delta.argmin(axis=0)
        if not np.all((delta<1.e-8).sum(axis=0)==1) or len(np.unique(idx))!=len(idx):
            raise ValueError('ambiguous plotted period')
        if t.min()<=0 or not np.isfinite(t).all():raise ValueError('plot ordinate')
        inside=(p>=1)&(p<=100)&(t>=1.e-10)&(t<=1.e7)
        # A series lacks some of the 728 catalog members. Enclose the
        # full count without assuming their unplotted amplitudes.
        missing=len(ids)-len(t)
        low=int(sum(t<.1))
        series.append(dict(term=term,encoded=len(t),within_axes=int(sum(inside)),
             below_100ms=low,below_100ms_within_axes=int(sum(inside&(t<.1))),unrepresented=missing,
             upper_count=low+missing,green_s=green,below_green=int(sum(t<green)),
             worst_period_fractional_error=np.max(delta.min(axis=0))))
        print(term,'marker count',len(t),'range',low,low+missing,'below green',sum(t<green))
    write(STARS,series)


def run(extract=False,fetch=False):
    if fetch and not SOURCE.exists():
        WORK.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL,timeout=180) as r:SOURCE.write_bytes(r.read())
    if extract or fetch:
        FOLDER.mkdir(exist_ok=True)
        src=contents()
        raster(src['post'])
        scatter(src['wind'])
        paths(src['solar'])
    histogram()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true')
    parser.add_argument('--fetch',action='store_true')
    args=parser.parse_args()
    run(args.extract,args.fetch)
