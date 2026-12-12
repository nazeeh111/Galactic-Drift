"""Two time estimators applied to the same data, with shared sign convention.

Method A fits the shift of an exposure-integrated symmetric linear spline learned
on training data. Method B pairs the observed left wing with the interpolated
right wing (and conversely). It does not reuse the fitted profile.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from physical import DAY

BKJD_ZERO=2454833
BTJD_ZERO=2457000
KEP_LC=1765.5/DAY


def mad(y):
    return 1.4826*np.median(abs(y-np.median(y)))


def hinge(x,exposure):
    """Average of max(x,0) over one centered rectangular exposure."""
    return np.where(x>=exposure/2,x,np.clip(x+exposure/2,0,exposure)**2/(2*exposure))


def tents(x,exposure,knots):
    """Symmetric normalized tent basis integrated before sampling."""
    h=knots[1]-knots[0]
    def side(q):
        d=q[:,None]-knots
        return (hinge(d+h,exposure)-2*hinge(d,exposure)+hinge(d-h,exposure))/h
    a=side(x)+side(-x)
    a[:,0]*=.5
    return a


def background(x,y):
    outer=abs(x)>.85
    if sum(outer)<4 or min(sum(x<-.85),sum(x>.85))<2: return None
    keep=outer
    base=np.column_stack((np.ones_like(x),x))
    for _ in range(2):
        c=np.linalg.lstsq(base[keep],y[keep],rcond=None)[0]
        d=y-base@c
        sig=max(mad(d[keep]),1.e-7)
        keep=outer&(abs(d)<4.5*sig)
        if keep.sum()<4: break
    return d,sig


def template(events,exposure,knots=20,output_exposure=None):
    """Each event contains x in units of nominal full duration and relative flux."""
    q=np.linspace(0,.73,knots)
    times=[]; depths=[]
    for x,y,*_ in events:
        b=background(x,y)
        if b is None: continue
        d,noise=b
        center=abs(x)<.20
        if sum(center)<2: continue
        scale=-np.median(d[center])
        if scale<5*noise: continue
        times.extend(x)
        depths.extend(-d/scale)
    if len(times)<knots*2: raise ValueError("too little template training coverage")
    u,v=np.array(times),np.array(depths)
    t=tents(u,exposure,q)
    penalty=np.diff(np.eye(knots),2,axis=0)
    w=(abs(v)<3).astype(float)
    for _ in range(4):
        gram=t.T@(t*w[:,None])
        prior=(np.trace(gram)/knots)*(.025*penalty.T@penalty+1.e-7*np.eye(knots))
        # Smooth center, no signal outside the eclipse.
        prior[0:2,0:2]+=np.array([[1.,-1.],[-1.,1.]])*.03*np.trace(gram)/knots
        c=np.linalg.solve(gram+prior,t.T@(w*v))
        err=v-t@c
        w=np.minimum(1.,4*max(mad(err),.003)/np.maximum(abs(err),1.e-12))
    c[-1]=0.
    if np.max(c)<.5: raise ValueError('no profile')
    # Tabulate dense interpolation of the already integrated basis for event fits.
    grid=np.linspace(-1.,1.,8001)
    shape=tents(grid,exposure if output_exposure is None else output_exposure,q)@c
    def model(x): return np.interp(x,grid,shape,left=0.,right=0.)
    return model


def minimize(fun,coarse=.22):
    # Find a local bracket even when secondary minima appear in the objective.
    xs=np.linspace(-coarse,coarse,11)
    costs=np.array([fun(x) for x in xs])
    j=int(np.argmin(costs))
    sol=minimize_scalar(fun,bounds=(xs[max(0,j-1)],xs[min(10,j+1)]),
                        method='bounded',options=dict(xatol=2.e-9))
    return sol.x


def shift(x,y,err,model):
    bg=background(x,y)
    if bg is None: raise ValueError('baseline')
    sigma=np.hypot(err,bg[1])
    w=np.median(sigma)/sigma
    def solve(delta,full=False):
        profile=model(x-delta)
        z=np.column_stack((np.ones(len(x)),x,-profile))
        params=np.linalg.lstsq(z*w[:,None],y*w,rcond=None)[0]
        res=y-z@params
        if full: return params,res,z
        return float(np.sum((w*res)**2))
    best=minimize(solve)
    params,res,z=solve(best,True)
    noise=max(mad(res),bg[1],np.median(err))
    w*=np.sqrt(np.minimum(1.,4*noise/np.maximum(1.e-12,abs(res))))
    best=minimize(solve)
    params,res,z=solve(best,True)
    deriv=params[-1]*(model(x-best+.00005)-model(x-best-.00005))/.0001
    tw=z*w[:,None]
    gradient=deriv*w-tw@np.linalg.lstsq(tw,deriv*w,rcond=None)[0]
    noise=max(noise,np.linalg.norm(w*res)/np.sqrt(max(1,len(x)-4)))
    if abs(best)>.20 or params[-1]<5*noise or np.linalg.norm(gradient)<1.e-9:
        raise ValueError('shape_or_depth')
    # Three-cadence moving correlation correction, bounded below by white noise.
    g=gradient*(w*res)
    score=np.sum(g*g)+sum(2*(1-k/4)*(g[k:]@g[:-k]) for k in range(1,4))
    se=max(noise/np.linalg.norm(gradient),np.sqrt(max(0.,score))/(gradient@gradient))
    return best,se,params[-1],noise,params[1]


def reflect(x,y,err):
    """Wing symmetry on integrated samples. A symmetric exposure preserves symmetry."""
    bg=background(x,y)
    if bg is None: raise ValueError('baseline')
    f,sig=bg
    use=(abs(x)<.66)
    if min(sum(use&(x<0)),sum(use&(x>0)))<3: raise ValueError('wing_coverage')
    a=x[use]; b=f[use]
    if np.max(np.diff(a))>max(.18,2.3*np.median(np.diff(x))):
        raise ValueError('gap')
    def objective(t,full=False):
        delta=b-np.interp(2*t-a,x,f)
        if full: return delta
        return float(delta@delta)
    best=minimize(objective,.17)
    r=objective(best,True)
    slope=(objective(best+1.e-5,True)-objective(best-1.e-5,True))/2.e-5
    if abs(best)>.16 or np.linalg.norm(slope)<1.e-9: raise ValueError('reflection_edge')
    # Pair residuals are duplicated. Factor sqrt(2) compensates for that.
    s=max(np.linalg.norm(r)/np.sqrt(max(1,len(r)-1)),np.sqrt(2)*max(sig,np.median(err)))
    return best,np.sqrt(2)*s/np.linalg.norm(slope)


def segments(t,y,err,ep,period,width,exposure):
    """Sorted days on one time origin. Return individual predicted events, including gaps."""
    if np.any(np.diff(t)<=0) or min(width,period,exposure)<=0 or width*3>=period:
        raise ValueError('invalid cadence or duration')
    for k in range(int(np.ceil((t[0]-ep)/period)),int(np.floor((t[-1]-ep)/period))+1):
        tc=ep+k*period
        a,b=np.searchsorted(t,[tc-1.35*width,tc+1.35*width])
        x=(t[a:b]-tc)/width
        if len(x)==0: continue
        yield k,tc,(x,y[a:b],err[a:b])


def coverage(event,exposure):
    x,y,e=event
    return (len(x)>=13 and sum(abs(x)<.65)>=7 and
        min(sum(x<-.85),sum(x>.85))>=2 and
        min(sum((x>0)&(x<.65)),sum((x<0)&(x>-.65)))>=3 and
        np.max(np.diff(x[abs(x)<.65]))<=max(.22,2.3*exposure))


def estimate(event,model,width):
    x,y,e=event
    a,sa,dep,rms,slope=shift(x,y,e,model)
    b,sb=reflect(x,y,e)
    return dict(a_s=a*width*DAY,sa_s=sa*width*DAY,b_s=b*width*DAY,
                sb_s=sb*width*DAY,depth=dep,noise=rms,baseline_slope=slope,
                n=len(x))
