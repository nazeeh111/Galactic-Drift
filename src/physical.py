"""SI units except where indicated explicitly. Positive LOS points away from SSB."""
import numpy as np

DAY = 86400.
YEAR = 365.25 * DAY
DECADE = 10 * YEAR
C = 299792458.
KPC = 3.085677581491367e19
GM = 1.3271244e20
RSUN = 6.957e8
MAS_RAD = np.pi / (180 * 3600 * 1e3)
A0 = 1e-10
Q0 = A0 * DECADE**2 / (2 * C)   # seconds per A0 per decade squared


def Galactic(l, b, d, vc=232., r0=8.2, nu=74.):
    """Illustrative log R plus harmonic z, input deg, kpc, km/s and km/s/kpc.

    Returns radial-field and vertical-field projections in units of A0.
    x goes from Galactocentre to Sun. nu is a local slope, not a global model.
    """
    l, b = np.deg2rad(l), np.deg2rad(b)
    nx, ny, nz = -np.cos(l)*np.cos(b), np.sin(l)*np.cos(b), np.sin(b)
    x, y = r0+d*nx, d*ny
    rr = x*x + y*y
    factor = 1.e6/(KPC*A0)
    return (vc**2 * (nx/r0 - (x*nx+y*ny)/rr) * factor,
            -nu**2 * d * nz**2 * factor)


def shk(pmra, pmdec, d):
    """Input mas/yr (pmra already includes cos dec) and kpc. Output in A0."""
    return (pmra**2+pmdec**2)*(MAS_RAD/YEAR)**2*(d*KPC)/A0


def contaminants(period_days, e=.01, omega=0., love=.16, quality=1.e6,
                 mass=(1.,1.), radius=(1.,1.), spin=(1.,1.)):
    """Chakrabarti et al. (2021 preprint), Eqs 4-8 & 10 evaluated separately.

    omega in radians, spin ratios to orbital mean motion. The independent
    precession terms do not account for interference between precession rates.
    """
    period = np.asarray(period_days)*DAY
    n = 2*np.pi/period
    a = (GM*sum(mass)/n**2)**(1/3)
    tides = sum(mass[1-i]/mass[i] * (radius[i]*RSUN/a)**5 for i in range(2))
    rot = sum(sum(mass)/mass[i] * (radius[i]*RSUN/a)**5 * spin[i]**2 for i in range(2))
    x = 1-e**2
    h = e*np.cos(omega)/(1+e*np.sin(omega))**3
    wt = (15/8)*(8+12*e**2+e**4)*x**-5 * love*tides
    wr = x**-2 * love*rot
    precession = 4*np.pi*h*x**1.5
    scale = DECADE**2/(2*period)
    return dict(tide_s=scale*(-27*np.pi/2)*tides/quality,
                gr_s=scale*36*np.pi*h*x**-.5*(n*a/C)**4,
                quad_tide_s=scale*precession*wt**2,
                quad_spin_s=scale*precession*wr**2)


def hst(ingress=3600., width=5*3600., ph=0., depth=.25, ppm=104.):
    """Projected timing Fisher sigma (s) for an integrated trapezoid.

    Six 56 minute blocks on assumed 96 min orbits. 'width' is the time
    between the ingress and egress half-depth points. Vary ph in seconds.
    """
    x = ((np.arange(6)[:,None]-2.5)*5760+(np.arange(28)-13.5)*120).ravel()-ph
    def hinge(z):
        return (np.maximum(z+60.,0.)**2-np.maximum(z-60.,0.)**2)/240.
    def trapezoid(z):
        return sum(sign*hinge(z-k) for sign,k in
            [(1,-(width+ingress)/2),(-1,-(width-ingress)/2),
             (-1,(width-ingress)/2),(1,(width+ingress)/2)])/ingress
    def instantaneous(z):
        return np.clip((width/2+ingress/2-abs(z))/ingress,0.,1.)
    slope = depth*(instantaneous(x+60.)-instantaneous(x-60.))/120.
    Z = np.column_stack((np.ones_like(x), x/1.e4, trapezoid(x)))
    s = slope-Z@np.linalg.lstsq(Z,slope,rcond=None)[0]
    return ppm*1.e-6/np.linalg.norm(s) if np.linalg.norm(s)>1.e-11 else np.inf
