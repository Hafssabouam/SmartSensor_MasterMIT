import numpy as np
def cusum(z,k=1):
    g=np.zeros((len(z),2)); a=b=0.
    for i,v in enumerate(z):
        if np.isfinite(v): a=max(0,a+v-k); b=max(0,b-v-k)
        g[i]=a,b
    return g.max(axis=1)
def calibrer(e):
    mu=float(np.median(e)); s=max(float(1.4826*np.median(abs(e-mu))),1e-9); h=max(20.,2.5*float(cusum(np.clip((e-mu)/s,-3,3)).max())); return mu,s,h
