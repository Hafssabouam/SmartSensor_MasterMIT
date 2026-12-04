import numpy as np
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
class MLP:
    def __init__(self,n=5,seed=42): self.n=n; self.seed=seed
    def fit(self,X,y,V,v):
        self.sx=StandardScaler().fit(X); self.sy=StandardScaler().fit(y[:,None]); A=self.sx.transform(X); B=self.sx.transform(V); t=self.sy.transform(y[:,None]).ravel(); self.net=MLPRegressor(hidden_layer_sizes=(self.n,),activation='tanh',learning_rate_init=.004,batch_size=64,alpha=1e-4,random_state=self.seed); self.history=[]; best=float('inf'); wait=0
        for i in range(400):
            self.net.partial_fit(A,t); err=float(np.sqrt(np.mean((self.sy.inverse_transform(self.net.predict(B)[:,None]).ravel()-v)**2))); self.history.append(err)
            if err<best: best=err; self.best_epoch=i+1; weights=deepcopy((self.net.coefs_,self.net.intercepts_)); wait=0
            else: wait+=1
            if wait>=40: break
        self.net.coefs_,self.net.intercepts_=weights; return self
    def predict(self,X): return self.sy.inverse_transform(self.net.predict(self.sx.transform(X))[:,None]).ravel()
