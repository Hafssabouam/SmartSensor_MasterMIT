from pathlib import Path
import pandas as pd
from config import FEATURES,TARGET
ROOT=Path(__file__).resolve().parent
def charger():
    lines=(ROOT/'Methane_Dataset.txt').read_text().splitlines(); i=next(i for i,l in enumerate(lines) if l.strip().lower()=='@data'); return pd.read_csv(ROOT/'Methane_Dataset.txt',skiprows=i+1,header=None,names=FEATURES+[TARGET])
