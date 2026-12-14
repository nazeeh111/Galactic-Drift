"""Primary residuals on the revised pair, in hours. TESS points are exploratory."""
from math import pi,sin,cos,sqrt,radians
from figures import fig,table,line,label,point,GRAY,LIGHT,TEAL,RUST,BLUE,INK


def build():
    def select(path):
        return [q for q in table(path) if q['kic']=='10686876' and q['kind']=='P']
    data=select('data/validation/kepler_times.csv')
    late=select('data/exploratory/pair_recentered.csv')+select('data/exploratory/additional_times.csv')
    def offset(model):
        return float(next(q['intercept_s'] for q in select('results/pair_orbit.csv')
               if q['method']=='a' and q['sample']=='shared' and q['model']==model))
    ref=float(next(q['period'] for q in table('data/validation/pair_geometry.csv') if q['kic']=='10686876'))
    t0=float(data[0]['bkjd'])-ref*int(data[0]['cycle'])
    slope=(2.6183818-ref)*86400./ref
    def orbit(t):
        M=(t+54833.-54971.)*2*pi/9600.
        E=M
        w=radians(178.8)
        for _ in range(12):E-=(E-.511*sin(E)-M)/(1.-.511*cos(E))
        return -757.*6.957e8/299792458.*((cos(E)-.511)*sin(w)+sqrt(1.-.511**2)*sin(E)*cos(w))
    c=fig('pair',151)
    x=lambda t:42.+439.*t/6000.
    y=lambda s:116.+s/100.
    label(c,3,139,'Primary O−C (h)',9.8,INK,'left',True)
    for left,txt,col,diamond in [(118,'Kepler',TEAL,False),(180,'TESS',RUST,True)]:
        point(c,left,142,col,2.7,diamond)
        label(c,left+8,139,txt,9,col)
    for left,txt,col,dash in [(246,'Period only',GRAY,True),(354,'Period + orbit',BLUE,False)]:
        line(c,left,142,left+20,142,col,1.3,dash)
        label(c,left+26,139,txt,9,col)
    for val in (0,-1,-2):
        level=y(val*3600.)
        line(c,42,level,481,level,LIGHT,.65)
        label(c,35,level-3,str(val).replace('-','−'),9,GRAY,'right')
    line(c,42,21,481,21,GRAY,.6)
    for t in range(0,6001,1000):
        label(c,x(t),8,str(t),8.6,GRAY,'center')
        line(c,x(t),18,x(t),21,GRAY,.65)
    label(c,267,101,'KIC 10686876',9.3,INK,'left',True)
    label(c,267,88,'Time in BKJD',9.0,GRAY)
    b=offset('period')
    line(c,x(0),y(b-slope*t0),x(6000),y(b+(6000-t0)*slope),GRAY,1.1,True)
    b=offset('orbit')
    model=lambda t:y(b+(t-t0)*slope+orbit(t))
    for t in range(0,6000,20):
        line(c,x(t),model(t),x(t+20),model(t+20),BLUE,1.25)
    for g,col,diamond in [(data,TEAL,False),(late,RUST,True)]:
        for q in g:
            xx,yy=x(float(q['bkjd'])),y(float(q['a_s']))
            if not 42.<xx<481. or not 21.<yy<131.:raise ValueError('clipped point')
            point(c,xx,yy,col,1.35 if diamond else 1.,diamond)
    c.showPage()
    c.save()


if __name__=='__main__':build()
