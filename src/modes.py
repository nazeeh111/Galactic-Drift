"""Supplemental acceleration-mode and conditioning audit on the measured panel."""
import numpy as np
from catalog import read,write,ICRS_TO_GAL
from field import Panel,OBS,OUT,IDS,vec,onehot,Q0,fit,nuisance
from projection import residual
from physical import KPC,A0


def analyze():
    rows=read(OBS/'matched.csv')
    p=Panel(rows)
    z=p.z()
    s=p.sigma
    sync=onehot(p.window)
    # Exact time coincidence at the mean of each observational block is a
    # counterfactual. The real time spread makes some aliases only approximate.
    common=sync@((sync.T@p.t)/sync.sum(0))
    g=232.**2*1.e6/(8.2*KPC*A0)
    gal_lon,gal_lat=np.deg2rad(p.star('l')),np.deg2rad(p.star('b'))
    x=np.cos(gal_lon)*np.cos(gal_lat)
    y=np.sin(gal_lon)*np.cos(gal_lat)
    b=np.sin(gal_lat)
    modes={'field':p.star('gal'),'plane':p.star('plane'),'vertical':p.star('vertical'),
           'distance':p.star('d50'),'constant':np.ones(len(rows)),'solar_projection':g*(p.dir@ICRS_TO_GAL[0]),
           'solar_rounded_keb':g*x,
           'sky_x':p.dir[:,0],'sky_y':p.dir[:,1],'sky_z':p.dir[:,2]}
    records=[]
    for label,t,q in [('actual',p.t,p.tau),('synchronized',common,Q0*common**2)]:
        design=nuisance(t,p.id,p.window,p.mission,p.dir,p.kind)
        cols=np.column_stack([q*value for value in modes.values()]+[a for a in (onehot(p.id)*q[:,None]).T])
        base=cols/s[:,None]
        a=residual(design/s[:,None],base)
        for i,key in enumerate(modes):
            raw=np.linalg.norm(base[:,i])
            projected=np.linalg.norm(a[:,i])
            records.append(dict(timing=label,mode=key,norm_before=raw,norm_after=projected,
                        information_fraction=(projected/raw)**2,
                        isolated_sigma=1/projected if projected/raw>1.e-9 else 'alias'))
        singular=np.linalg.svd(a[:,len(modes):],compute_uv=False)
        write(OUT/('per_star_modes_'+label+'.csv'),[dict(order=i+1,singular_value=v,ratio=v/singular[0])
                   for i,v in enumerate(singular)])
        print(label,'rank at relative 1e-9',np.sum(singular>1.e-9*singular[0]))
    write(OUT/'response_modes.csv',records)
    # No relation between plane and z amplitudes imposed here.
    estimates=[]
    for label,cols in [('plane_z',{'plane':modes['plane'],'vertical':modes['vertical']}),
        ('local_gradient',{name:modes['distance']*a for name,a in
                  zip(['xx','yy','zz','xy','xz','yz'],[x*x,y*y,b*b,2*x*y,2*x*b,2*y*b])})]:
        design=np.column_stack([p.tau*v for v in cols.values()])
        out=residual(z/s[:,None],np.column_stack((design,p.y))/s[:,None])
        r=out[:,:-1]; response=out[:,-1]
        u,d,vh=np.linalg.svd(r,full_matrices=False)
        if d[-1]<d[0]*1.e-10: raise ValueError(label+' ill conditioned')
        cov=(vh.T/d**2)@vh
        theta=(vh.T/d)@(u.T@response)
        sd=np.sqrt(np.diag(cov))
        corr=cov/np.outer(sd,sd)
        for i,k in enumerate(cols):
            estimates.append(dict(model=label,column=k,coefficient=theta[i],sigma=sd[i],
               condition=d[0]/d[-1],max_abs_correlation=max(abs(np.delete(corr[i],i)))))
        write(OUT/('correlation_'+label+'.csv'),[dict(column=k,**dict(zip(cols,corr[i]))) for i,k in enumerate(cols)])
    write(OUT/'components.csv',estimates)
    print(estimates[:2])


if __name__=='__main__': analyze()
