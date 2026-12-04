"""Révision: comparaison chronologique, sans interpolation future ni cibles en entrée."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from config import *
from donnees import charger
from modeles import Lineaire,MLP
import validation as va, supervision as sv
p=argparse.ArgumentParser(); p.add_argument('--graine',type=int,default=GRAINE); seed=p.parse_args().graine
out=Path('resultats')/f'qualite_air_graine_{seed}'; out.mkdir(parents=True,exist_ok=True)
for sub in ['figures','modeles']: (out/sub).mkdir(exist_ok=True)
d=charger(FICHIER,ENTREES,GAZ,TS_MIN); X=d.X.replace(-200,np.nan); Y=d.y_mesure.replace(-200,np.nan)
# Preserve original per-target chronological boundaries from the archived preprocessing.
import pretraitement as pt,regresseurs as rg
old=rg.construire_regresseurs(pt.nettoyer(d.X),[0]); details={}; criteria={}; supervision={}; sensitivity={}
# causal features, missing inputs excluded consistently; no future values
F=X.copy(); F.columns=[f'{c}(k-0)' for c in X]; D=F.copy()
for lag in [1,2,3,6,24]:
    shifted=X.shift(lag).where((d.temps-d.temps.shift(lag)).eq(pd.Timedelta(hours=lag)),axis=0)
    D=pd.concat([D,shifted.add_suffix(f'(k-{lag})')],axis=1)
# same rows for every candidate, retain current inputs only requirement; past missing values filled with current input
for c in X:
    for lag in [1,2,3,6,24]: D[f'{c}(k-{lag})']=D[f'{c}(k-{lag})'].fillna(X[c])
for g, cfg in GAZ.items():
    _, yo=rg.aligner_gaz(old,Y[cfg['colonne']]); a,v,t=rg.decouper_chrono(yo.index,*REGLAGES['fractions']); bounds=(v[0],t[0]); idx=F.dropna().index.intersection(Y[cfg['colonne']].dropna().index); a=idx[idx<bounds[0]]; v=idx[(idx>=bounds[0])&(idx<bounds[1])]; t=idx[idx>=bounds[1]]; y=Y[cfg['colonne']]; ya,yv,yt=y.loc[a],y.loc[v],y.loc[t]
    candidates=[]
    def add(name,m,features,fit=True):
        if fit: m.fit(features.loc[a],ya)
        pv=np.maximum(0,m.predict(features.loc[v])); score=va.metriques(yv,pv)['RMSE']; candidates.append((score,name,m,features)); return score
    lin=Lineaire().fit(F.loc[a],ya); add('Linéaire',lin,F,False)
    mlps=[]
    for h in [8,24,48]:
        m=MLP(h,seed,epoques_max=120,patience=15).fit(F.loc[a],ya,F.loc[v],yv); mlps.append((add(f'MLP {h}',m,F,False),h,m))
    _,h,mlp=min(mlps,key=lambda z:z[0])
    for features,label in [(F,'statique'),(D,'dynamique')]:
        for degree in ([2,3] if label=='statique' else [2]): add(f'Ridge polynomial {degree} {label}',make_pipeline(StandardScaler(),PolynomialFeatures(degree,include_bias=False),StandardScaler(),Ridge(alpha=10)),features)
        for depth in [3,6]: add(f'Boosting {depth} {label}',HistGradientBoostingRegressor(max_iter=200,max_depth=depth,l2_regularization=2,random_state=seed,early_stopping=False),features)
        add(f'ExtraTrees {label}',ExtraTreesRegressor(n_estimators=80,min_samples_leaf=5,n_jobs=2,random_state=seed),features)
    score,name,m,features=min(candidates,key=lambda z:z[0]); pred=lambda model, f, i: np.maximum(0,model.predict(f.loc[i])); pl=pred(lin,F,t); pm=pred(mlp,F,t); pp=pred(m,features,t); pv=pred(m,features,v)
    def metrics(y,p):
        r=va.metriques(y,p); r['R2']=float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)); return r
    ml,mm,mf=metrics(yt,pl),metrics(yt,pm),metrics(yt,pp); tab=va.verdict(mf,ml,float(yt.std()),cfg['criteres']); criteria[g]=tab.to_dict('records'); valid=bool(tab.ok.all());
    joblib.dump({'model':m,'columns':list(features.columns),'clip_min':0,'bounds':bounds},out/'modeles'/f'{g}.joblib'); joblib.dump(lin,out/'modeles'/f'{g}_lineaire.joblib'); joblib.dump(mlp,out/'modeles'/f'{g}_mlp.joblib')
    pd.DataFrame({'date':d.temps.loc[t],'mesure':yt,'lineaire':pl,'mlp':pm,'retenu':pp}).to_csv(out/f'predictions_{g}.csv',index=False)
    pd.DataFrame([(n,s) for s,n,_,_ in candidates],columns=['modele','RMSE_validation']).to_csv(out/f'comparaison_{g}.csv',index=False)
    # Supervision on contiguous test segment; calibration validation only
    groups=pd.Series(t,index=t).diff().ne(1).cumsum(); segment=max(groups.groupby(groups).groups.values(),key=len); ix=t[t.isin(segment)]; yy=y.loc[ix].to_numpy(); ps=pred(m,features,ix); cal=sv.calibrer(yv.to_numpy()-pv); scenarios={}; debut=len(ix)//4; duree=len(ix)-debut
    for fault in ['normal','maintenance','biais','derive','gel']:
        obs=yy.copy() if fault=='normal' else sv.injecter_defaut(yy,fault,debut,duree,6*cal['sigma']); res=sv.superviser(obs,ps,cal); switched=np.flatnonzero(res['source']=='logiciel'); alarm=res['alarme']; detected=bool(np.any(switched>=debut)) if fault=='maintenance' else bool(alarm is not None and alarm>=debut); scenarios[fault]={'alarme':alarm,'basculements':int(len(switched)),'detecte':detected if fault!='normal' else None};
    supervision[g]={'disponible':True,'parametres':cal,'scenarios':scenarios,'n':len(ix)}
    details[g]={'lineaire':ml,'mlp':mm,'ensemble':{},'retenu':name,'modele_retenu':mf,'neurones':h,'erreur_validation':{'lineaire':candidates[0][0]/float(ya.std()),'mlp':min(z[0] for z in mlps)/float(ya.std())},'observations':{'total':len(idx),'apprentissage':len(a),'validation':len(v),'controle':len(t)},'valide':valid}
    fig,ax=plt.subplots(figsize=(10,4)); ax.plot(d.temps.loc[t],yt,label='Mesure',alpha=.7); ax.plot(d.temps.loc[t],pp,label=name,alpha=.7); ax.set_title(g); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/'figures'/f'06_suivi_{g}.png'); plt.close(fig)
    fig,ax=plt.subplots(); ax.scatter(yt,pp,s=4,alpha=.4); ax.set(xlabel='Mesure',ylabel='Estimation',title=g); fig.savefig(out/'figures'/f'06_4plot_{g}.png'); plt.close(fig)
    print(g,name,mf,valid,flush=True)
    # persist after each gas
    data={'graine':seed,'details':details,'criteres':criteria,'supervision':supervision,'sensibilite':sensitivity,'valide_par_gaz':{k:r['valide'] for k,r in details.items()},'valide':len(details)==len(GAZ) and all(r['valide'] for r in details.values())}; data.update({key:{k:r[key] for k,r in details.items()} for key in ['lineaire','mlp','ensemble','retenu']}); (out/'metriques.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
lines=['# Rapport AirQuality — révision','', 'Seuils originaux conservés. Sélection par RMSE validation uniquement. Contrôle historique déjà consulté dans le projet original : une nouvelle campagne indépendante est nécessaire pour une validation prospective.', '', '| Gaz | Modèle | R | RMSE | Verdict |','|---|---|---:|---:|---|']
for g,r in details.items():
    m=r['modele_retenu']; lines.append(f"| {g} | {r['retenu']} | {m['R']:.4f} | {m['RMSE']:.4f} | {'VALIDÉ' if r['valide'] else 'NON VALIDÉ'} |")
for g,rows in criteria.items():
    lines.extend(['',f'## {g}', '',pd.DataFrame(rows).to_string(index=False),'',str(supervision[g])])
(out/'rapport.md').write_text('\n'.join(lines),encoding='utf-8')
