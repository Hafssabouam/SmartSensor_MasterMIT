"""Métriques de régression du tutoriel, complétées par R²."""

import numpy as np


def metriques(y, y_est):
    """Comparer des paires alignées et finies. Le résidu vaut mesuré moins estimé."""
    y = np.asarray(y, dtype=float).ravel()
    y_est = np.asarray(y_est, dtype=float).ravel()
    if y.shape != y_est.shape or not y.size:
        raise ValueError("La mesure et l'estimation doivent contenir les mêmes paires non vides.")
    if not (np.isfinite(y).all() and np.isfinite(y_est).all()):
        raise ValueError("Les paires évaluées doivent être finies.")
    erreur = y - y_est
    total = np.square(y - y.mean()).sum()
    return {
        "R": float(np.corrcoef(y, y_est)[0, 1]) if total and np.ptp(y_est) else np.nan,
        "R2": float(1 - np.square(erreur).sum() / total) if total else np.nan,
        "RMSE (ppm)": float(np.sqrt(np.mean(erreur ** 2))),
        "MAE (ppm)": float(np.abs(erreur).mean()),
        "Biais (ppm)": float(erreur.mean()),
    }


def rappel_niveaux_eleves(y, estime, segments, seuil, tolerance=3):
    """Compter les points au seuil inclusif, appariés dans leur segment."""
    observes = y.ge(seuil)
    signales = estime.ge(seuil)
    groupes = signales.groupby(segments, sort=False)
    voisinage = signales.copy()
    for d in range(1, tolerance + 1):
        voisinage |= groupes.shift(d, fill_value=False) | groupes.shift(-d, fill_value=False)
    total = int(observes.sum())
    retrouves = int((observes & voisinage).sum())
    return retrouves / total if total else np.nan, retrouves, total


def autocorrelation(residus, segments, retard):
    """Normalisation du tutoriel, avec produits limités à un même segment."""
    if retard < 0:
        raise ValueError("Le retard doit être positif ou nul.")
    centres = residus - residus.mean()
    denominateur = centres.pow(2).sum()
    retardes = centres.groupby(segments, sort=False).shift(retard)
    if not denominateur or not retardes.notna().any():
        return np.nan
    return float((centres * retardes).sum() / denominateur)


def criteres_acceptation(mlp, lineaire, sigma, criteres):
    """Évaluer les quatre critères pédagogiques fixés avant Test."""
    import pandas as pd

    biais_relatif = abs(mlp["Biais (ppm)"]) / sigma if sigma > 0 else np.nan
    gain = lineaire["RMSE (ppm)"] / mlp["RMSE (ppm)"] if mlp["RMSE (ppm)"] else np.inf
    valeurs = (
        ("R", mlp["R"], ">=", criteres["R_min"]),
        ("RMSE (ppm)", mlp["RMSE (ppm)"], "<=", criteres["RMSE_max_ppm"]),
        ("RMSE linéaire / RMSE MLP", gain, ">=", criteres["gain_min"]),
        ("|Biais| / écart-type CO", biais_relatif, "<=", criteres["biais_relatif_max"]),
    )
    table = pd.DataFrame(valeurs, columns=["Critère", "Résultat", "Opérateur", "Seuil"])
    ok = np.where(table["Opérateur"].eq(">="), table["Résultat"].ge(table["Seuil"]),
                  table["Résultat"].le(table["Seuil"]))
    table["Verdict"] = np.where(ok, "OK", "NON OK")
    return table


def transitions_observees(donnees, horodatage, colonnes):
    """Repérer deux paliers mesurés stables de 5 points, séparés par un point."""
    import pandas as pd

    lignes = []
    fenetres = []
    taille = 5
    for _, bloc in donnees.groupby("Segment", sort=False):
        prochain = taille
        for i in range(taille, len(bloc) - taille):
            if i < prochain:
                continue
            avant = bloc.iloc[i - taille:i][colonnes]
            apres = bloc.iloc[i + 1:i + taille + 1][colonnes]
            delta = apres.median() - avant.median()
            mesure = colonnes[0]
            if (abs(delta[mesure]) < 2 or np.ptp(avant[mesure]) > 0.15
                    or np.ptp(apres[mesure]) > 0.15):
                continue
            lignes.append({
                horodatage: bloc[horodatage].iloc[i],
                "Palier avant (ppm)": avant[mesure].median(),
                "Palier après (ppm)": apres[mesure].median(),
                **{f"Variation {nom} (ppm)": delta[nom] for nom in colonnes},
            })
            fenetres.append(bloc.iloc[i - taille:i + taille + 1])
            prochain = i + 2 * taille + 1
    noms = [horodatage, "Palier avant (ppm)", "Palier après (ppm)",
            *(f"Variation {nom} (ppm)" for nom in colonnes)]
    return pd.DataFrame(lignes, columns=noms), fenetres
