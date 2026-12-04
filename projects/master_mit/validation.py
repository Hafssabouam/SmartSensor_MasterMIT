"""Étapes 3 et 6 : découpage chronologique, métriques et verdict sur le bloc de contrôle."""
import numpy as np
import pandas as pd

from config import BLOCS
from pretraitement import preparer_dataset


def decoupage_chronologique(meta):
    """Renvoie {bloc: positions des lignes}. Remplace l'ancien LeaveOneGroupOut (non chronologique)."""
    indices = {nom: np.flatnonzero(meta["batch"].isin(batchs).to_numpy()) for nom, batchs in BLOCS.items()}

    # Contrôle 1 : chaque ligne est dans un bloc et un seul
    toutes = np.concatenate(list(indices.values()))
    if len(toutes) != len(set(toutes)) or len(toutes) != len(meta):
        raise ValueError("Les blocs ne couvrent pas toutes les lignes une seule fois : vérifier BLOCS.")

    # Contrôle 2 : l'ordre du temps est respecté (tout le bloc précédent est plus ancien)
    exp = meta["exp"].to_numpy()
    noms = list(BLOCS)
    for avant, apres in zip(noms, noms[1:]):
        if exp[indices[avant]].max() >= exp[indices[apres]].min():
            raise ValueError(f"'{avant}' n'est pas entièrement avant '{apres}' : le temps est mélangé.")
    return indices


def metriques(y, y_est):
    """R, RMSE, MAE, biais (e = y - y_est)."""
    y, y_est = np.asarray(y, float).ravel(), np.asarray(y_est, float).ravel()
    e = y - y_est
    r = float(np.corrcoef(y, y_est)[0, 1]) if np.std(y_est) > 0 else float("nan")
    return {"R": r, "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAE": float(np.mean(np.abs(e))), "biais": float(e.mean())}


def verdict(m, m_ref, sigma_y, crit, nom_ref, retenu_est_reference=False):
    """Tableau critère / valeur / exigence / verdict, à recopier dans le rapport."""
    if retenu_est_reference:
        gain, ok_gain, exig_gain = 1.0, True, "non applicable (la référence est le modèle retenu)"
    else:
        gain = m_ref["RMSE"] / m["RMSE"]
        ok_gain, exig_gain = gain >= crit["gain_min"], f">= {crit['gain_min']}"
    biais_rel = abs(m["biais"]) / sigma_y
    lignes = [
        ("R sur le bloc de contrôle", m["R"], f">= {crit['R_min']}", m["R"] >= crit["R_min"]),
        ("RMSE", m["RMSE"], f"<= {crit['RMSE_max']}", m["RMSE"] <= crit["RMSE_max"]),
        (f"Gain RMSE vs {nom_ref}", gain, exig_gain, ok_gain),
        ("|biais| / écart-type de y", biais_rel, f"<= {crit['biais_max']}", biais_rel <= crit["biais_max"]),
    ]
    return pd.DataFrame(lignes, columns=["critere", "valeur", "exigence", "ok"])


def verifier_validation():
    """Point de contrôle étape 3 : affiche les 3 blocs et vérifie qu'ils respectent le temps."""
    _, y, meta = preparer_dataset()
    blocs = decoupage_chronologique(meta)

    print("=== DECOUPAGE CHRONOLOGIQUE (apprentissage -> validation -> contrôle) ===")
    for nom, idx in blocs.items():
        m = meta.iloc[idx]
        print(f"{nom:14s} {len(idx):3d} lignes | exp {m['exp'].min()}-{m['exp'].max()} | sessions : "
              f"{', '.join(m['batch'].unique())}")
        for cible in y.columns:
            print(f"{'':14s} {cible} niveaux : {sorted(y[cible].iloc[idx].unique())}")
    print("OK : aucun mélange du temps.")
    return blocs


if __name__ == "__main__":
    verifier_validation()