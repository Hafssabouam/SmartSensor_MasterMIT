import numpy as np
from sklearn.metrics import r2_score
def metriques(y,p):
    e=y-p; return dict(R=float(np.corrcoef(y,p)[0,1]),R2=float(r2_score(y,p)),RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),biais=float(e.mean()),negatifs=int((p<0).sum()))
