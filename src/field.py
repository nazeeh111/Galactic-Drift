"""Catalog geometry, matched panel and projected acceleration templates."""
import numpy as np
from catalog import ROOT,CAT,read,xyz,write
from design import distance
from physical import Galactic,shk,Q0,DAY,DECADE
from projection import fit,nuisance,onehot,basis

DESIGN=ROOT/'data/design'
OBS=ROOT/'data/observations'
OUT=ROOT/'results'
SIM=ROOT/'simulations'
BASE=700.  # common BKJD origin, not per system
PAIRS=read(DESIGN/'pairs.csv')
IDS=[p[k] for p in PAIRS for k in ['near','far']]
MEMBER={k:(i//2+1,(-1 if i%2==0 else 1)) for i,k in enumerate(IDS)}
CATALOG={r['kic']:r for r in read(CAT)}
GAIA={r['kic']:r for r in read(DESIGN/'dr3.csv')}


def astrometry(db='dr3',offset=0.,scale=1.35):
    tab={}
    for key in IDS:
        row,g=CATALOG[key],GAIA[key]
        ra,dec,px,err,u,v,eu,ev=[float(g[c]) for c in
                   ('ra','dec','parallax','parallax_error','pmra','pmdec','pmra_error','pmdec_error')]
        p=xyz([row['ra'],ra-16*u/3600000/np.cos(np.deg2rad(dec))],
              [row['dec'],dec-16*v/3600000])
        delta=np.linalg.norm(p[0]-p[1])*206264.806
        if delta>.5: raise ValueError('bad epoch-propagated match '+key)
        if db=='dr2':
            px,err,u,v=[float(row[k]) for k in ('plx','eplx','pmra','pmdec')]
        q,prob=distance(px,err,offset,scale)
        l,b=float(row['l']),float(row['b'])
        plane,vertical=Galactic(l,b,q[2])
        pair,sign=MEMBER[key]
        tab[key]=dict(kic=key,tic=row['tic'],source_id=g['source_id'],pair=pair,sign=sign,
            d16=q[1],d50=q[2],d84=q[3],p_near=prob,delta_arcsec=delta,ruwe=float(g['ruwe']),
            l=l,b=b,ra=ra,dec=dec,mu_ra=u,mu_dec=v,sig_ra=eu,sig_dec=ev,
            plane=plane,vertical=vertical,gal=plane+vertical,shk=shk(u,v,q[2]))
    return tab


def calendar(bkjd):
    return f'K{int((bkjd-120)//90):02d}'


def vec(rows,key,dtype=float):
    return np.array([r[key] for r in rows],dtype=dtype)


class Panel:
    """One row per star, type and calendar window. No overlap across rows."""
    def __init__(self,rows,stars=None,method='a'):
        self.rows=rows
        self.stars=astrometry() if stars is None else stars
        self.id=vec(rows,'kic',str)
        self.window=vec(rows,'window',str)
        self.kind=vec(rows,'kind',str)
        self.mission=np.array([w[0] for w in self.window])
        self.t=(vec(rows,'bkjd')-BASE)*DAY/DECADE
        self.pair=np.array([MEMBER[k][0] for k in self.id])
        self.sign=np.array([MEMBER[k][1] for k in self.id])
        self.tau=Q0*self.t**2
        # E[t^2] is not E[t]^2 for a finite window.
        if 'second' in rows[0]: self.tau=Q0*vec(rows,'second')
        self.sigma=vec(rows,'s'+method+'_s')
        self.raw=vec(rows,method+'_s')
        self.y=self.raw-self.tau*self.star('shk')
        self.x=self.tau*self.star('gal')
        self.dir=xyz(self.star('ra'),self.star('dec'))
        self.extra=onehot(self.id)*self.tau[:,None]

    def star(self,name):
        return np.array([self.stars[k][name] for k in self.id])

    def z(self,mode='sky'):
        w=None if mode=='ephemeris' else self.window
        m=None if mode in ('ephemeris','clock') else self.mission
        sky=self.dir if mode in ('sky','personal','free','ties','sky2') else None
        z=nuisance(self.t,self.id,w,m,sky,self.kind)
        if mode=='free': z=np.column_stack((z,self.extra))
        if mode in ('personal','ties'):
            u=onehot(np.char.add(self.id,self.kind))*(self.mission=='T')[:,None]
            z=np.column_stack((z,u))
            if mode=='personal': z=np.column_stack((z,u*self.t[:,None]))
        if mode=='sky2':
            a,b,c=self.dir.T
            v=onehot(self.window)
            z=np.column_stack([z]+[v*k[:,None] for k in (a*b,a*c,b*c,a*a-b*b,3*c*c-1)])
        return z

    def solve(self,mode='sky',*,override=None,response=None,sig=None):
        return fit(self.x if override is None else override,
             self.y if response is None else response,self.z(mode),self.sigma if sig is None else sig)

    def difference(self,mode='clock'):
        """Apply far-minus-near within the same window and eclipse label to all columns.

        With asynchronous events, D times the ephemeris columns remains in
        the regression. Fitting only a straight line to differences would not
        be exact. Retained rows are disjoint so diagonal errors propagate.
        """
        groups={}
        for i,keys in enumerate(zip(self.pair,self.kind,self.window)):
            side=groups.setdefault(keys,{})
            if self.sign[i] in side: raise ValueError('duplicate group')
            side[self.sign[i]]=i
        pairs=[(g[1],g[-1]) for g in groups.values() if len(g)==2]
        if not pairs: raise ValueError('no matched windows')
        f,n=np.array(pairs).T
        z=self.z(mode)
        r=fit(self.x[f]-self.x[n],self.y[f]-self.y[n],z[f]-z[n],
              np.hypot(self.sigma[f],self.sigma[n]))
        h=np.zeros(len(self.rows))
        h[f]=r['h']; h[n]=-r['h']
        r.update(h=h,n_diff=len(f))
        return r


def shared_rows(rows):
    from collections import Counter
    labels=[(MEMBER[r['kic']][0],r['kind'],r['window']) for r in rows]
    count=Counter(labels)
    if max(count.values())>2: raise ValueError('duplicate measurements')
    return [r for r,l in zip(rows,labels) if count[l]==2]


def diagnostic(panel):
    out=[]
    for mode in ['ephemeris','clock','trend','sky','sky2','ties','personal','free']:
        try:
            fit0=panel.solve(mode)
            out.append(dict(model=mode,n=len(panel.rows),rank=fit0['rank'],dof=fit0['dof'],
                    scale=fit0['theta'],sigma=fit0['se'],chi2=fit0['chi2'],fraction=fit0['retained']))
        except ValueError as e:
            if 'identifiable' not in str(e): raise
            rank=basis(panel.z(mode)/panel.sigma[:,None]).shape[1]
            out.append(dict(model=mode,n=len(panel.rows),rank=rank,dof=len(panel.rows)-rank,
                        scale='alias',sigma='inf',chi2='',fraction=0.))
    return out
