
"""Capteur logiciel AirQuality : apprentissage indépendant des quatre gaz."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import donnees
import pretraitement as pt
import regresseurs as rg
import validation as va

from config import ENTREES, FICHIER, GAZ, GRAINE, REGLAGES
from modeles import MLP, Lineaire, Ensemble


parser = argparse.ArgumentParser()
parser.add_argument("--graine", type=int, default=GRAINE)
graine = parser.parse_args().graine

DOSSIER = Path("resultats") / f"qualite_air_graine_{graine}"
DOSSIER.mkdir(parents=True, exist_ok=True)

NOMS = list(GAZ)


def metriques_json(y, pred):
    return va.metriques(y, pred)


def nettoyer_json(obj):
    if isinstance(obj, dict):
        return {str(k): nettoyer_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [nettoyer_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


print("\n========== CAPTEUR LOGICIEL AIRQUALITY ==========")

# 1. Chargement
d = donnees.charger(FICHIER, ENTREES, GAZ, 60)

print("Nombre de lignes :", len(d.X))
print("Nombre d'entrées :", len(ENTREES))
print("Gaz :", NOMS)

# 2. Nettoyage des entrées
X = pt.nettoyer(d.X)

# IMPORTANT : ne jamais interpoler les gaz de référence.
# -200 devient NaN ; chaque gaz conserve ses propres observations.
Y = pt.marquer_invalides(d.y_mesure)

# 3. Construction des régresseurs
retards = REGLAGES["retards_communs"]
R_complet = rg.construire_regresseurs(X, retards)

resultats = {}
criteres_json = {}
erreurs_validation = {}
sensibilite = {}
modeles_retenus = {}
supervision = {}

for i, g in enumerate(NOMS):
    print(f"\n========== GAZ : {g} ==========")

    colonne = GAZ[g]["colonne"]
    cible = Y[colonne]

    # Alignement indépendant : on ne dépend plus des autres gaz.
    R, y = rg.aligner_gaz(R_complet, cible)

    if len(R) < 100:
        raise ValueError(f"Pas assez de données valides pour {g}.")

    # Découpage chronologique propre à chaque gaz.
    idx_a, idx_v, idx_c = rg.decouper_chrono(
        R.index, *REGLAGES["fractions"]
    )

    Ra, Rv, Rc = R.loc[idx_a], R.loc[idx_v], R.loc[idx_c]
    ya, yv, yc = y.loc[idx_a], y.loc[idx_v], y.loc[idx_c]

    sigma = float(ya.std())
    if not np.isfinite(sigma) or sigma == 0:
        raise ValueError(f"Écart-type d'apprentissage invalide pour {g}.")

    print(
        f"Observations : {len(R)} | "
        f"Apprentissage : {len(Ra)} | "
        f"Validation : {len(Rv)} | "
        f"Contrôle : {len(Rc)}"
    )

    # 4. Modèle linéaire
    lineaire = Lineaire().fit(Ra, ya)
    pred_lin_val = lineaire.predict(Rv)
    pred_lin_test = lineaire.predict(Rc)

    m_lin = metriques_json(y.loc[idx_c], pred_lin_test)

    # 5. Recherche du meilleur MLP sur validation
    essais = {}
    erreurs = {}

    for h in REGLAGES["grille_cachees"]:
        modele = MLP(h, graine=graine).fit(Ra, ya, Rv, yv)
        prediction = modele.predict(Rv)

        erreurs[h] = va.erreur_normalisee(
            yv.to_numpy(),
            prediction,
            sigma
        )
        essais[h] = modele

        print(f"MLP {h} neurones : erreur validation = {erreurs[h]:.4f}")

    h_opt = min(erreurs, key=erreurs.get)
    mlp = essais[h_opt]

    pred_mlp_val = mlp.predict(Rv)
    pred_mlp_test = mlp.predict(Rc)

    # 6. Comparaison des modèles sur validation
    err_lin = va.erreur_normalisee(
        yv.to_numpy(), pred_lin_val, sigma
    )
    err_mlp = va.erreur_normalisee(
        yv.to_numpy(), pred_mlp_val, sigma
    )

    if err_mlp <= err_lin:
        retenu = "MLP"
        modele_final = mlp
        pred_test = pred_mlp_test
    else:
        retenu = "Linéaire"
        modele_final = lineaire
        pred_test = pred_lin_test

    m_final = metriques_json(y.loc[idx_c], pred_test)

    # 7. Critères scientifiques inchangés
    crit = GAZ[g]["criteres"]

    tableau = va.verdict(
        m_final,
        m_lin,
        float(y.loc[idx_c].std()),
        crit
    )

    criteres_json[g] = tableau.to_dict("records")

    valide = bool(tableau["ok"].all())

    print("Modèle retenu :", retenu)
    print("R :", round(m_final["R"], 4))
    print("RMSE :", round(m_final["RMSE"], 4))
    print(tableau.to_string(index=False))
    print("Verdict :", "VALIDÉ" if valide else "NON VALIDÉ")

    # 8. Sensibilité physique
    capteur = GAZ[g]["capteur_principal"]
    nom_colonne = f"{capteur}(k-0)"

    try:
        test_sens = va.essai_sensibilite(
            modele_final,
            Ra,
            R.columns,
            capteur,
            float(X.loc[idx_a, capteur].std()),
            0,
            GAZ[g]["signe_attendu"]
        )
    except (ValueError, KeyError, IndexError):
        test_sens = {"ok": False, "erreur": "Test non réalisable"}

    sensibilite[g] = test_sens

    # 9. Ensemble : comparaison supplémentaire
    graines_ens = [
        graine + 100 * (j + 1)
        for j in range(REGLAGES["n_graines_ensemble"])
    ]

    ensemble = Ensemble(h_opt, graines_ens).fit(
        Ra, ya, Rv, yv
    )

    pred_ens = ensemble.predict(Rc)
    m_ens = metriques_json(y.loc[idx_c], pred_ens)

    print("RMSE linéaire :", round(m_lin["RMSE"], 4))
    print("RMSE MLP :", round(metriques_json(y.loc[idx_c], pred_mlp_test)["RMSE"], 4))
    print("RMSE ensemble :", round(m_ens["RMSE"], 4))

    # Conservation des résultats
    resultats[g] = {
        "lineaire": m_lin,
        "mlp": metriques_json(y.loc[idx_c], pred_mlp_test),
        "ensemble": m_ens,
        "retenu": retenu,
        "modele_retenu": m_final,
        "neurones": h_opt,
        "erreur_validation": {
            "lineaire": err_lin,
            "mlp": err_mlp
        },
        "observations": {
            "total": len(R),
            "apprentissage": len(Ra),
            "validation": len(Rv),
            "controle": len(Rc)
        },
        "valide": valide
    }

    modeles_retenus[g] = modele_final
    erreurs_validation[g] = erreurs

    supervision[g] = {
        "disponible": False,
        "message": "Supervision à recalibrer indépendamment pour chaque gaz."
    }


# 10. Verdict global
valide_gaz = {
    g: resultats[g]["valide"]
    for g in NOMS
}

valide_global = all(valide_gaz.values())

bilan = {
    "graine": graine,
    "methode": "Un modèle indépendant par gaz",
    "lineaire": {
        g: resultats[g]["lineaire"] for g in NOMS
    },
    "mlp": {
        g: resultats[g]["mlp"] for g in NOMS
    },
    "ensemble": {
        g: resultats[g]["ensemble"] for g in NOMS
    },
    "retenu": {
        g: resultats[g]["retenu"] for g in NOMS
    },
    "criteres": criteres_json,
    "sensibilite": sensibilite,
    "supervision": supervision,
    "valide_par_gaz": valide_gaz,
    "valide": valide_global,
    "details": resultats
}

(DOSSIER / "metriques.json").write_text(
    json.dumps(nettoyer_json(bilan), indent=2, ensure_ascii=False),
    encoding="utf-8"
)

# 11. Rapport
lignes = [
    "# Rapport - Capteur logiciel AirQuality",
    "",
    f"Graine : {graine}",
    "",
    "Modèles indépendants entraînés pour chaque gaz.",
    "",
    "| Gaz | Modèle retenu | R | RMSE | MAE | Verdict |",
    "|---|---|---:|---:|---:|---|"
]

for g in NOMS:
    r = resultats[g]
    m = r["modele_retenu"]

    lignes.append(
        f"| {g} | {r['retenu']} | {m['R']:.4f} | "
        f"{m['RMSE']:.4f} | {m['MAE']:.4f} | "
        f"{'VALIDÉ' if r['valide'] else 'NON VALIDÉ'} |"
    )

lignes += ["", "## Critères d'acceptation", ""]

for g in NOMS:
    lignes += [
        f"### {g}",
        "",
        criteres_json[g].__str__(),
        ""
    ]

lignes += [
    "",
    "## Verdict global",
    "",
    "**" + ("VALIDÉ" if valide_global else "NON VALIDÉ") + "**"
]

(DOSSIER / "rapport.md").write_text(
    "\n".join(lignes),
    encoding="utf-8"
)

print("\n============================================")
print("RÉSULTATS FINAUX")
for g in NOMS:
    print(g, ":", "VALIDÉ" if valide_gaz[g] else "NON VALIDÉ")
print("VERDICT GLOBAL :", "VALIDÉ" if valide_global else "NON VALIDÉ")
print("Rapport :", DOSSIER / "rapport.md")
print("============================================")
