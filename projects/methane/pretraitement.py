import numpy as np
def diagnostics(x):
    med=x.median(); mad=(x-med).abs().median()*1.4826
    return ((x-x.mean()).abs()>3*x.std()).sum(), ((x-med).abs()>3*mad.replace(0,np.nan)).sum()
def hampel_glissant(x):
    def flag(a):
        m=np.median(a); s=1.4826*np.median(abs(a-m)); return float(s>0 and abs(a[len(a)//2]-m)>6*s)
    return x.rolling(41,center=True,min_periods=41).apply(flag,raw=True).sum()
