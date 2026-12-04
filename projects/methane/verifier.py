from chargement import charger,ROOT
from regresseurs import decouper,xy
from supervision import cusum
from validation import metriques
import numpy as np,joblib,json,pandas as pd
p=ROOT/'resultats'; d=charger(); parts=decouper(d)
assert d.shape==(13368,8) and np.isfinite(d.to_numpy()).all()
assert parts['Train'].index[-1]+6<parts['Validation'].index[0]
assert parts['Validation'].index[-1]+6<parts['Test'].index[0]
X,y=xy(parts['Test']); saved=pd.read_csv(p/'etape6/predictions.csv')
for name,path in [('lineaire','etape4/lineaire.joblib'),('mlp','etape5/mlp.joblib')]:
    m=joblib.load(p/path); assert np.allclose(m.predict(X),saved[name]); assert np.isfinite(m.predict(X)).all()
assert cusum(np.zeros(100)).max()==0 and cusum(np.ones(100)*2).max()==100
assert metriques(np.array([1,2,3]),np.array([1,2,3]))['RMSE']==0
for i in range(1,9): assert any((p/f'etape{i}').iterdir()); print(f'Etape {i}: fichiers presents')
print('Verification des partitions, predictions rechargees et fonctions: OK')
