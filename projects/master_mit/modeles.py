import numpy as np
import pandas as pd

import config as cfg
from pretraitement import preparer_dataset
from regresseurs import creer_regresseurs, creer_mlp
from validation import decoupage_chronologique, metriques, verdict


def _rmse(y, y_est):
    return metriques(np.asarray(y), np.asarray(y_est))["RMSE"]


def _lignes(bloc, pos, nom, cible, y, pred, meta):
    """Une ligne par experience : reel, prediction, erreur."""
    reel = y[cible].iloc[pos].to_numpy()
    m = meta.iloc[pos]
    return pd.DataFrame({
        "Experiment": m["exp"].to_numpy(),
        "Batch": m["batch"].to_numpy(),
        "Gas": m["gas"].to_numpy(),
        "Bloc": bloc,
        "Modele": nom,
        "Cible": cible,
        "Valeur_reelle": reel,
        "Prediction": pred,
        "Erreur": reel - pred,
    })


def evaluer_modeles():
    cfg.creer_dossiers()
    X, y, meta = preparer_dataset()
    blocs = decoupage_chronologique(meta)
    app, val, ctrl = blocs["apprentissage"], blocs["validation"], blocs["controle"]

    predictions, choix_modele, choix_neurones, metr_ctrl = [], [], [], []

    for cible in cfg.CIBLES:
        print(f"\n######## CIBLE : {cible} ########")
        Xa, ya = X.iloc[app], y[cible].iloc[app]
        Xv, yv = X.iloc[val], y[cible].iloc[val]
        Xc, yc = X.iloc[ctrl], y[cible].iloc[ctrl]

        # 1) Architecture du MLP : choisie sur la VALIDATION
        rmse_arch = {}
        for arch in cfg.NEURONES:
            mlp = creer_mlp(arch).fit(Xa, ya)
            rmse_arch[arch] = _rmse(yv, mlp.predict(Xv))
            choix_neurones.append({"Cible": cible, "Architecture": str(arch),
                                   "RMSE_validation": rmse_arch[arch]})
        meilleure = min(rmse_arch, key=rmse_arch.get)
        print("Architecture MLP retenue :", meilleure)

        # 2) Les trois candidats, entraines sur l'apprentissage seulement
        candidats = creer_regresseurs()
        candidats[f"MLP {meilleure}"] = creer_mlp(meilleure)
        rmse_val = {}
        for nom, modele in candidats.items():
            modele.fit(Xa, ya)
            pred_v = modele.predict(Xv)
            rmse_val[nom] = _rmse(yv, pred_v)
            predictions.append(_lignes("validation", val, nom, cible, y, pred_v, meta))

        # 3) Modele retenu : plus petit RMSE sur la VALIDATION
        retenu = min(rmse_val, key=rmse_val.get)
        print("Modele retenu :", retenu)
        for nom, r in rmse_val.items():
            choix_modele.append({"Cible": cible, "Modele": nom,
                                 "RMSE_validation": r, "Retenu": nom == retenu})

        # 4) Controle : utilise UNE fois, seulement retenu + reference
        m_ctrl = {}
        for nom in dict.fromkeys([retenu, cfg.REFERENCE]):
            pred_c = candidats[nom].predict(Xc)
            predictions.append(_lignes("controle", ctrl, nom, cible, y, pred_c, meta))
            m_ctrl[nom] = metriques(yc.to_numpy(), pred_c)
            metr_ctrl.append({"Cible": cible, "Modele": nom, **m_ctrl[nom]})

        # 5) Verdict contre les criteres fixes dans config.py
        v = verdict(m_ctrl[retenu], m_ctrl[cfg.REFERENCE], yc.std(),
                    cfg.CRITERES[cible], cfg.REFERENCE,
                    retenu_est_reference=(retenu == cfg.REFERENCE))
        print(v.round(4).to_string(index=False))
        print("ACCEPTE" if v["ok"].all() else "NON ACCEPTE")
        v.to_csv(cfg.RESULTS_DIR / f"verdict_{cible}.csv", index=False)

    pd.concat(predictions, ignore_index=True).to_csv(
        cfg.RESULTS_DIR / "predictions.csv", index=False)
    pd.DataFrame(choix_modele).to_csv(
        cfg.RESULTS_DIR / "choix_modele_validation.csv", index=False)
    pd.DataFrame(choix_neurones).to_csv(
        cfg.RESULTS_DIR / "choix_neurones_validation.csv", index=False)
    pd.DataFrame(metr_ctrl).to_csv(
        cfg.RESULTS_DIR / "metriques_controle.csv", index=False)
    print("\nFichiers enregistres dans", cfg.RESULTS_DIR)


if __name__ == "__main__":
    evaluer_modeles()