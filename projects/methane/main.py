from pathlib import Path
import json, hashlib
import numpy as np,pandas as pd,joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import *
from chargement import charger,ROOT
from pretraitement import diagnostics,hampel_glissant
from regresseurs import decouper,xy
from modeles import MLP,LinearRegression
from validation import metriques
from supervision import cusum,calibrer

def run():
    d=charger(); out=ROOT/'resultats'; dirs=[out/f'etape{i}' for i in range(1,9)]
    for p in dirs:p.mkdir(parents=True,exist_ok=True)
    def save(i,name): plt.tight_layout(); plt.savefig(dirs[i-1]/(name+'.png'),dpi=140); plt.close()
    parts=decouper(d); tr,va,te=[parts[k] for k in ('Train','Validation','Test')]; A,y=xy(tr); V,v=xy(va); T,t=xy(te)
    assert np.isfinite(d.to_numpy()).all() and d.PD.isin([0,1]).all()
    audit={'rows':len(d),'columns':len(d.columns),'missing':int(d.isna().sum().sum()),'duplicate_rows_retained':int(d.duplicated().sum()),'sha256':hashlib.sha256((ROOT/'Methane_Dataset.txt').read_bytes()).hexdigest(),'partitions':{k:len(x) for k,x in parts.items()},'purged':12}
    (dirs[0]/'audit.json').write_text(json.dumps(audit,indent=2)); tr.describe().to_csv(dirs[0]/'statistiques_train.csv'); tr.corr().to_csv(dirs[0]/'correlations.csv'); plt.figure(figsize=(10,3)); plt.plot(tr.MM116_pred); plt.ylabel('CH4 (%)'); save(1,'cible_train'); plt.figure(figsize=(7,6)); plt.imshow(tr.corr(),vmin=-1,vmax=1,cmap='coolwarm'); plt.xticks(range(8),d.columns,rotation=45); plt.yticks(range(8),d.columns); plt.colorbar(); save(1,'correlations')
    a,b=diagnostics(tr); c=hampel_glissant(tr); pd.DataFrame({'3sigma':a,'Hampel':b,'Hampel_local':c}).to_csv(dirs[1]/'diagnostics.csv'); plt.figure(figsize=(9,4)); pd.DataFrame({'3sigma':a,'Hampel':b,'local':c}).plot.bar(ax=plt.gca()); save(2,'alertes'); (dirs[1]/'decision.txt').write_text('Aucune correction: alertes statistiques non confirmees, valeurs finies. Repetitions et DMM116 negatif conserves.')
    lag=pd.DataFrame({f: [tr[f].shift(i).corr(tr[TARGET]) for i in range(16)] for f in FEATURES}); lag.to_csv(dirs[2]/'retards_train.csv'); lag.plot(figsize=(9,4)); plt.xlabel('Retard (lignes)'); save(3,'retards'); pd.DataFrame({'partition':parts.keys(),'n':[len(x) for x in parts.values()]}).to_csv(dirs[2]/'partitions.csv',index=False)
    lin=LinearRegression().fit(A,y); joblib.dump(lin,dirs[3]/'lineaire.joblib'); pd.Series(np.r_[lin.intercept_,lin.coef_],index=['intercept']+FEATURES).to_csv(dirs[3]/'coefficients.csv'); pd.DataFrame({k:metriques(yy,lin.predict(xx)) for k,(xx,yy) in [('Train',(A,y)),('Validation',(V,v))]}).T.to_csv(dirs[3]/'metriques.csv'); plt.figure(figsize=(8,4)); plt.plot(v[:500],label='Mesure future'); plt.plot(lin.predict(V)[:500],label='Lineaire'); plt.legend(); save(4,'validation')
    candidates=[]; models=[]
    for n in [5,10,15,20,30]:
        m=MLP(n).fit(A,y,V,v); models.append(m); candidates.append({'neurones':n,'epoch':m.best_epoch,'RMSE':min(m.history)}); plt.plot(m.history,label=str(n))
    plt.legend(); plt.ylabel('RMSE validation (%)'); save(5,'apprentissage'); pd.DataFrame(candidates).to_csv(dirs[4]/'architectures.csv',index=False); m=models[int(np.argmin([q['RMSE'] for q in candidates]))]; joblib.dump(m,dirs[4]/'mlp.joblib'); pd.DataFrame({k:metriques(yy,m.predict(xx)) for k,(xx,yy) in [('Train',(A,y)),('Validation',(V,v))]}).T.to_csv(dirs[4]/'metriques.csv')
    # thresholds fixed from training range before held-out evaluation
    thresholds={'R_min':.9,'RMSE_max':.15*float(np.ptp(y)),'gain_min':1.05,'biais_norm_max':.2,'niveau_haut':float(np.quantile(y,.95))}; (dirs[5]/'seuils.json').write_text(json.dumps(thresholds,indent=2)); p=lin.predict(T); q=m.predict(T); base=T[:,1]; metrics={k:metriques(t,z) for k,z in [('Lineaire',p),('MLP',q),('Persistance',base)]}; high=t>=thresholds['niveau_haut'];
    for k,z in [('Lineaire',p),('MLP',q),('Persistance',base)]: metrics[k]['rappel_haut']=float(np.mean(z[high]>=thresholds['niveau_haut'])) if high.any() else None
    pd.DataFrame(metrics).T.to_csv(dirs[5]/'metriques.csv'); pd.DataFrame({'index':te.index,'cible':t,'lineaire':p,'mlp':q,'persistance':base}).to_csv(dirs[5]/'predictions.csv',index=False); plt.figure(figsize=(11,4)); plt.plot(t[:600],label='Cible'); plt.plot(p[:600],label='Lineaire'); plt.plot(q[:600],label='MLP'); plt.legend(); save(6,'comparaison');
    for name,z in [('lineaire',p),('mlp',q)]:
        e=t-z; fig,ax=plt.subplots(2,2,figsize=(9,6)); ax[0,0].plot(e); ax[0,1].scatter(e[:-1],e[1:],s=2); ax[1,0].hist(e,bins=40); from scipy.stats import probplot; probplot(e,plot=ax[1,1]); save(6,'residus_'+name)
    verdict={'R':metrics['MLP']['R']>=thresholds['R_min'],'RMSE':metrics['MLP']['RMSE']<=thresholds['RMSE_max'],'gain':metrics['Lineaire']['RMSE']/metrics['MLP']['RMSE']>=1.05,'biais':abs(metrics['MLP']['biais'])/np.std(y)<=.2}; mu,s,h=calibrer(v-m.predict(V)); (dirs[6]/'calibration.json').write_text(json.dumps(dict(mu=mu,sigma=s,h=h,k=1),indent=2)); scenarios={}; start=len(t)//3; end=min(len(t),start+300)
    for name in ['normal','maintenance','biais','derive','gel']:
        obs=t.copy(); n=end-start
        if name=='maintenance': obs[start:end]=np.nan
        if name=='biais': obs[start:end]+=4*s
        if name=='derive': obs[start:end]+=np.linspace(0,6*s,n)
        if name=='gel': obs[start:end]=obs[start]
        g=cusum(np.clip((obs-q-mu)/s,-3,3)); alarm=(g>h)|~np.isfinite(obs); hits=np.flatnonzero(alarm[start:end]); scenarios[name]={'alarme_dans_fenetre':bool(len(hits)),'delai_lignes':int(hits[0]) if len(hits) else None,'alarmes_avant':int(alarm[:start].sum())}; pd.DataFrame({'reference':obs,'prediction':q,'cusum':g,'alarme':alarm}).to_csv(dirs[6]/(name+'.csv'),index=False); plt.figure(figsize=(10,3)); plt.plot(g); plt.axhline(h,color='r'); plt.axvspan(start,end,alpha=.15); save(7,name)
    robust=[]
    for seed in range(1,6):
        r=MLP(m.n,seed).fit(A,y,V,v); robust.append({'seed':seed,'RMSE_validation':min(r.history)})
    pd.DataFrame(robust).to_csv(dirs[7]/'robustesse.csv',index=False); summary={'audit':audit,'architecture':[7,m.n,1],'epoch':m.best_epoch,'metrics':metrics,'verdict':verdict,'supervision':scenarios,'robustesse':robust}; (dirs[7]/'metriques.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item())); print(json.dumps(summary,indent=2,default=lambda x:x.item()))
if __name__=='__main__':run()
