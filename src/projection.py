"""Weighted nuisance projections. Rank is checked before reporting an estimate."""
import numpy as np


def onehot(keys):
    return (np.asarray(keys)[:,None] == np.unique(keys)).astype(float)


def basis(matrix, rtol=1.e-11):
    norm = np.linalg.norm(matrix,axis=0)
    use = norm>0
    u,s,_ = np.linalg.svd(matrix[:,use]/norm[use],full_matrices=False)
    return u[:,s>rtol*s.max(initial=0.)]


def residual(z, x):
    q = basis(z)
    return x-q@(q.T@x)


def fit(x, y, z, sigma):
    """Frisch-Waugh-Lovell, returning linear influence weights for diagnostics.

    sigma is a vector of 1-sigma errors, or a full covariance matrix.
    """
    x,y,z,sigma = [np.asarray(a,float) for a in (x,y,z,sigma)]
    if sigma.ndim==2:
        L = np.linalg.cholesky(sigma)
        zx = np.linalg.solve(L,np.column_stack((z,x)))
    else:
        if np.any(sigma<=0): raise ValueError('nonpositive sigma')
        zx = np.column_stack((z,x))/sigma[:,None]
    if not np.isfinite(zx).all(): raise ValueError("nonfinite design")
    u = basis(zx[:,:-1])
    v = zx[:,-1]
    r = v-u@(u.T@v)
    info = r@r
    if info <= 1.e-20*max(v@v,1.e-100):
        raise ValueError('no identifiable component')
    h = (np.linalg.solve(L.T,r) if sigma.ndim==2 else r/sigma)/info
    theta = h@y
    yw = np.linalg.solve(L,y-theta*x) if sigma.ndim==2 else (y-theta*x)/sigma
    err = yw-u@(u.T@yw)
    return dict(theta=float(theta),se=float(info**-.5),retained=float(info/(v@v)),
                rank=int(u.shape[1]),dof=int(len(x)-u.shape[1]-1),chi2=float(err@err),
                h=h,whitened=err)


def nuisance(t, star, window=None, mission=None, direction=None, kind=None,
             degree=1, extra=None):
    """t is in decades on one global origin. Directions are unit vectors.
    Each column is evaluated at the actual timestamp, even within a window.
    """
    t = np.asarray(t)[:,None]
    ids = np.asarray(star).astype(str)
    if kind is not None:
        ids = np.char.add(np.char.add(ids,'_'),np.asarray(kind).astype(str))
    s = onehot(ids)
    cols=[s*t**k for k in range(degree+1)]
    if window is not None:
        cols.append(onehot(window))
    if mission is not None:
        m=onehot(mission)
        cols.extend([m,m*t])
    if direction is not None:
        if window is None: raise ValueError("direction requires a window basis")
        w=onehot(window)
        # An invertible rotation of centered Cartesian directions improves
        # conditioning in a narrow cone. Keep all three projected axes.
        vectors=np.asarray(direction)
        # Use a fixed rotation in the Kepler field so train/test gauges agree.
        a,b=np.deg2rad([293.,44.])
        rot=np.array([[-np.sin(a),np.cos(a),0.],
                      [-np.sin(b)*np.cos(a),-np.sin(b)*np.sin(a),np.cos(b)],
                      [np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)]])
        tangent=vectors@rot.T
        tangent[:,2]-=1.
        cols.extend([w*q[:,None] for q in tangent.T])
    if extra is not None: cols.append(extra)
    return np.column_stack(cols)
