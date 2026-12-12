"""Compact summaries of primary and secondary dates relative to the Kepler reference."""
from statistics import median
from figures import fig,table,line,label,point,GRAY,LIGHT,TEAL,RUST,BLUE,INK

GROUPS=((14,15),(40,41),(54,55),(74,75),(81,82))
LABELS=('2019 Jul','2021 Jul','2022 Aug','2024 Jan','2024 Aug','2025 HST')


def build():
    obs=table('data/observations/ffi_times.csv')
    hst=table('results/hst_midpoints.csv')
    alt=table('results/hst_aperture_checks.csv')
    c=fig('ffi',254)
    label(c,3,240,'Timing residual (s)',9.7,INK,'left',True)
    for x,name,col,diamond in ((135,'Primary',TEAL,False),(203,'Secondary',RUST,True),
                               (299,'HST optical shape',BLUE,False),(420,'HST disks',INK,True)):
        point(c,x,243,col,2.7,diamond)
        label(c,x+7,240,name,8.4,col)
    for i,k in enumerate(['6131659','9284741']):
        bottom=136 if i==0 else 24
        lo,hi,marks=((-45.,155.,(0,50,100)) if i==0 else (-365.,135.,(-300,-200,-100,0)))
        x=lambda j:74+73*j
        y=lambda val:bottom+88*(val-lo)/(hi-lo)
        label(c,41,bottom+92,'KIC '+k,9.6,INK,'left',True)
        for v in marks:
            line(c,39,y(v),483,y(v),LIGHT if v else GRAY,.55,v==0)
            label(c,33,y(v)-3,str(v).replace('-','−'),8.5,GRAY,'right')
        line(c,39,bottom,483,bottom,GRAY,.65)
        line(c,401,bottom,401,bottom+88,LIGHT,.9)
        for j,ss in enumerate(GROUPS):
            for kind,col,off in [('P',TEAL,-7),('S',RUST,7)]:
                use=[float(q['a_s']) for q in obs if q['kic']==k and q['a_flag']=='ok'
                      and q['kind']==kind and int(q['sector']) in ss]
                xx=x(j)+off
                assert lo<min(use)<=max(use)<hi
                line(c,xx,y(min(use)),xx,y(max(use)),col,.85)
                for v in [min(use),max(use)]:
                    line(c,xx-2,y(v),xx+2,y(v),col,.85)
                point(c,xx,y(median(use)),col,2.8,kind=='S')
        model=next(q for q in hst if q['kic']==k and q['method']=='A' and
                   q['baseline']=='orbit' and q['rate']=='center')
        disk=next(q for q in alt if q['kic']==k and q['rate']=='center')
        for off,v,col in [(-7,float(model['delta_s']),BLUE),(7,float(disk['disk_ramp_s']),INK)]:
            assert lo<v<hi
            point(c,x(5)+off,y(v),col,3.0,col==INK)
        if i==1:
            for j,t in enumerate(LABELS):label(c,x(j),8,t,8.5,GRAY,'center')
    c.save()


if __name__=='__main__':build()
