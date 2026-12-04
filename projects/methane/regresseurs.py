from config import FEATURES,TARGET,HORIZON
def decouper(d):
    a=int(.7*len(d)); b=int(.85*len(d)); return {'Train':d.iloc[:a-HORIZON], 'Validation':d.iloc[a:b-HORIZON], 'Test':d.iloc[b:]}
def xy(d): return d[FEATURES].to_numpy(),d[TARGET].to_numpy()
