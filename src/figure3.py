"""Read the visible sampling of Fig. 3a as a diagnostic, never as precise photometry.

Only the calibration and aggregate precision checks are released. The
separate optical simulation uses a fitted Kepler template, not the raster.
"""
import argparse
from io import BytesIO
import numpy as np
from catalog import read,write,ROOT
from forecast_figures import contents
from physical import DAY
from projection import residual,onehot
from tables import sha

RASTER=ROOT/'data/verification/proposal_sampling.csv'
OPTICAL=ROOT/'data/verification/proposal_optical.npy'
RESULT=ROOT/'simulations/proposal_marginal.csv'
NOISE=104.e-6
DURATION=.21*DAY


def spans(mask,gap=1):
    ix=np.flatnonzero(mask)
    return [v for v in np.split(ix,np.flatnonzero(np.diff(ix)>gap)+1) if len(v)]


def marker_y(blue,x0,dx,y_end,sign,radius):
    # The latest point covers part of the preceding point. Read in reverse
    # order and mask already fitted markers. A soft edge permits antialiasing.
    xs=[];ys=[];costs=[]
    for i in range(27,-1,-1):
        x=x0+i*dx
        y=ys[-1] if ys else y_end
        xx=np.arange(round(x)-11,round(x)+12)
        yy=np.arange(round(y)-29,round(y)+30)
        a,b=np.meshgrid(xx,yy)
        data=blue[np.ix_(yy,xx)]
        keep=np.ones(a.shape,bool)
        for px,py in zip(xs[-4:],ys[-4:]):keep&=(a-px)**2+(b-py)**2>9.7**2
        a,b,data=a[keep],b[keep],data[keep]
        centers=y+.25*(np.arange(-6,80)*sign if ys else np.arange(-16,17))
        d=np.hypot(a-x,b-centers[:,None])
        mask=d<9.
        v=np.clip(radius+.5-d,0.,1.)
        loss=(((data-v)**2)*mask).sum(1)/mask.sum(1)
        j=np.argmin(loss)
        xs.append(x);ys.append(centers[j]);costs.append(loss[j])
    if max(costs)>.18:raise ValueError('circle localization failed')
    return np.array(ys[::-1]),max(costs)


def measure(image):
    r,g,b=image.astype(float)[:,:,:3].transpose(2,0,1)
    if r.shape!=(660,1960):raise ValueError('unexpected image dimensions')
    blue=np.clip((b-r)/150.,0.,1.)
    blue[:,1212:]=0.
    clusters=spans(blue.max(0)>.5,18)
    if len(clusters)!=5:raise ValueError('check sampling groups')
    xt=np.array([v.mean() for v in spans((r[569:574,:1230]<160).sum(0)>2,2) if v.mean()>110])
    yt=np.array([v.mean() for v in spans((r[:568,101:105]<160).sum(1)>2,2)])
    sx,zx=np.polyfit(np.arange(-3,4)*.05,xt,1)
    sy,zy=np.polyfit(np.arange(1.05,.69,-.05),yt,1)
    # Rows in the flat portions distinguish the exposed blue edge of each
    # marker from the black stroke of its successor. Fit their spacing
    # excluding the last circle, which has no full successor.
    flat=[]
    for j in (0,3,4):
        s=clusters[j]
        parts=[v for v in spans(blue[140]>.5) if min(s)<=v[0]<=max(s)]
        if len(parts)!=28:raise ValueError('unexpected sample count on the flat')
        step,origin=np.polyfit(np.arange(27),[v[0] for v in parts[:-1]],1)
        flat.append((j,step,origin))
    dx=np.mean([m for j,m,c in flat])
    orbit,offset=np.polyfit([j for j,m,c in flat],[c for j,m,c in flat],1)
    width=dx/sx*DAY
    result=[]
    for radius in (7.4,7.6,7.8):
        shift=offset+radius-.5
        t=(shift+np.arange(5)[:,None]*orbit+dx*np.arange(28)[None,:]-zx)*DAY/sx
        y1,c1=marker_y(blue,shift+orbit,dx,496.,-1.,radius)
        y2,c2=marker_y(blue,shift+2*orbit,dx,298.,1.,radius)
        flux=np.ones((5,28))
        flux[1]=(y1-zy)/sy
        flux[2]=(y2-zy)/sy
        if np.max(np.diff(flux[1]))>.002 or np.min(np.diff(flux[2]))<-.002:raise ValueError('nonmonotonic')
        for n in (3,5,7):
            # Fit a local quadratic through the adjacent positions. Flat
            # out-of-eclipse groups are assigned zero derivative exactly.
            slope=np.zeros_like(flux)
            for i in range(28):
                lo=min(max(i-n//2,0),28-n)
                idx=np.arange(lo,lo+n)
                u=(idx-i)*width
                slope[1:3,i]=np.polyfit(u,flux[1:3,idx].T,2)[1]
            def fisher(Z):
                x=slope.ravel() if Z is None else residual(Z,slope.ravel())
                return NOISE/np.linalg.norm(x)
            baseline=np.column_stack((np.ones(t.size),t.ravel(),flux.ravel()))
            orbits=np.column_stack((onehot(np.repeat(np.arange(5),28)),t.ravel(),flux.ravel()))
            result.append(dict(radius=radius,local_points=n,visible_groups=len(clusters),
                     markers_per_group=28,px_per_day=sx,px_per_flux=abs(sy),max_edge_loss=max(c1,c2),
                     center_spacing_s=width,interval_s=orbit/sx*DAY,first_marker_s=t[0,0],
                     max_slope_sinv=np.max(abs(slope)),known_s=fisher(None),baseline_s=fisher(baseline),
                     per_orbit_s=fisher(orbits),needed_ppm_known=.1*np.linalg.norm(slope)*1.e6))
    return result


def train():
    from photometry import RAW
    from timing import KEP_LC,segments,coverage,template
    p=RAW/'04144236.00.lc.data'
    if sha(p)!='83171e046d1fedc1d015b8d24432bb7fcb6bc107643116eb23604170b0557b7f':
        raise ValueError('proposal input changed')
    t,f,s=np.loadtxt(p,usecols=[0,6,7]).T
    m=np.isfinite(t+f+s)&(f>0)&(s>0)
    w=DURATION/DAY
    inputs=segments(t[m]-54833.,f[m],s[m],140.645777,22.9134572,w,KEP_LC)
    data=[d for n,tc,d in inputs if tc<700 and coverage(d,KEP_LC/w)]
    func=template(data,KEP_LC/w,output_exposure=120./DAY/w)
    profile=func(np.linspace(-1.,1.,8001))
    np.save(OPTICAL,profile,allow_pickle=False)


def timing(t,profile,groups,mode,rng,count,step=.02,limit=24.):
    n=len(t)
    grid=np.linspace(-limit,limit,int(round(2.*limit/step))+1)
    basis=np.linspace(-1.,1.,len(profile))
    def shape(u):return np.interp(u/DURATION,basis,profile,left=0.,right=0.)*.25/profile[len(profile)//2]
    u=shape(t)
    y=1.-u[:,None]+NOISE*rng.standard_normal((n,count))
    z=np.column_stack(((onehot(groups) if mode=='orbit' else np.ones((n,1))),t))
    q=np.linalg.qr(z,mode='reduced')[0]
    remove=lambda a:a-q@(q.T@a)
    # Flat priors on the linear baseline and eclipse depth. At each trial
    # date project off the baseline, then marginalize the remaining depth.
    W=remove(shape(t[:,None]-grid[None,:]))
    norm=np.linalg.norm(W,axis=0)
    y=remove(y)/NOISE
    logpost=.5*((W/norm).T@y)**2-np.log(norm)[:,None]
    logpost-=logpost.max(axis=0)
    if np.max(logpost[[0,-1]])>-14.:raise ValueError('expand midpoint prior')
    mass=np.exp(logpost)
    mass/=mass.sum(axis=0)
    mean=grid@mass
    spread=np.sqrt(grid**2@mass-mean**2)
    err=NOISE/np.linalg.norm(residual(np.column_stack((z,u)),(shape(t+1)-shape(t-1))/2.))
    return dict(mode=mode,n=n,replicates=count,grid_step_s=step,grid_limit_s=limit,fisher_s=err,
           mean_bias_s=mean.mean(),scatter_s=mean.std(ddof=1),posterior_sd_s=np.median(spread),
           posterior_sd_p05_s=np.quantile(spread,.05),posterior_sd_p95_s=np.quantile(spread,.95),
           within_196_sd=np.mean(abs(mean)<=1.96*spread),max_edge_log_ratio=logpost[[0,-1]].max())


def run():
    info=read(RASTER)
    p=np.load(OPTICAL,allow_pickle=False)
    if p.shape!=(8001,):raise ValueError('wrong template')
    mid=next(r for r in info if r['radius']=='7.6' and r['local_points']=='5')
    for name in ('center_spacing_s','interval_s','known_s','baseline_s','per_orbit_s','needed_ppm_known'):
        x=np.array([float(q[name]) for q in info])
        print(name,x.min(),x.max(),flush=True)
    samples=[]
    for kind in ('visible','six','six_visible_phase'):
        N=5 if kind=='visible' else 6
        groups=np.repeat(np.arange(N),28)
        j=np.tile(np.arange(28),N)
        if kind=='six':t=(groups-2.5)*5760.+(j-13.5)*120.
        else:t=float(mid['first_marker_s'])+float(mid['interval_s'])*groups+float(mid['center_spacing_s'])*j
        for mode in ('linear','orbit'):
            a=timing(t,p,groups,mode,np.random.default_rng(20211216),1024)
            print(kind,mode,a['fisher_s'],a['posterior_sd_s'],a['scatter_s'],flush=True)
            samples.append(dict(design=kind,**a))
    write(RESULT,samples)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--extract',action='store_true')
    ap.add_argument('--train',action='store_true')
    a=ap.parse_args()
    if a.extract:
        from PIL import Image
        write(RASTER,measure(np.asarray(Image.open(BytesIO(contents()['post'])))))
    if a.train:train()
    if not (a.extract or a.train):run()
