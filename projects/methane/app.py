from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib, pandas as pd, numpy as np, json
from chargement import ROOT, charger
from config import FEATURES
P=ROOT/'resultats'
app=FastAPI(title='Methane Soft Sensor')
app.mount('/resultats',StaticFiles(directory=P),name='resultats')
models={k:joblib.load(P/v) for k,v in {'Lineaire':'etape4/lineaire.joblib','MLP':'etape5/mlp.joblib'}.items()}
class Mesure(BaseModel):
    values: list[float]
@app.get('/api/data')
def data():
    d=charger(); return {'summary':json.loads((P/'etape8/metriques.json').read_text()),'features':FEATURES,'example':d[FEATURES].iloc[0].tolist(),'min':d[FEATURES].min().tolist(),'max':d[FEATURES].max().tolist(),'preview':d.head(15).to_dict('records')}
@app.post('/api/predict')
def predict(m:Mesure):
    x=np.asarray(m.values,dtype=float)
    if x.shape!=(7,) or not np.isfinite(x).all() or x[4] not in (0,1): raise HTTPException(422,'Sept valeurs finies requises, PD = 0 ou 1')
    return {k:float(v.predict(x.reshape(1,-1))[0]) for k,v in models.items()}
@app.get('/api/replay/{scenario}')
def replay(scenario:str):
    if scenario not in ['normal','maintenance','biais','derive','gel']: raise HTTPException(404)
    d=pd.read_csv(P/'etape7'/f'{scenario}.csv'); return json.loads(d.to_json(orient='records'))
@app.get('/',response_class=HTMLResponse)
def home(): return (ROOT/'interface.html').read_text(encoding='utf-8')
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
