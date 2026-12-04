"""Supervision causale adaptée du chapitre 10 du tutoriel."""

import numpy as np
import pandas as pd


def cusum(z, segments, k=1.0, h=np.inf, z_max=3.0):
    """Calculer les deux cumuls écrêtés et les franchissements du seuil."""
    scores = np.zeros((len(z), 2))
    gp = gm = 0.0
    precedent = None
    for i, (valeur, segment) in enumerate(zip(z, segments, strict=True)):
        if segment != precedent or not np.isfinite(valeur):
            gp = gm = 0.0
        if np.isfinite(valeur):
            valeur = np.clip(valeur, -z_max, z_max)
            gp = max(0.0, gp + valeur - k)
            gm = max(0.0, gm - valeur - k)
        scores[i] = gp, gm
        precedent = segment
    return scores[:, 0], scores[:, 1], scores.max(axis=1) > h


def calibrer(residus, segments, k=1.0, marge=2.5, z_max=3.0, h_min=20.0):
    """Calculer médiane, MAD et seuil sur les résidus de Validation."""
    e = np.asarray(residus, dtype=float)
    finis = e[np.isfinite(e)]
    if not finis.size:
        raise ValueError("Aucun résidu fini pour la calibration.")
    mu = float(np.median(finis))
    mad = float(np.median(np.abs(finis - mu)))
    sigma = 1.4826 * mad
    if sigma <= 0:
        raise ValueError("La MAD de calibration doit être strictement positive.")
    gp, gm, _ = cusum((e - mu) / sigma, segments, k=k, z_max=z_max)
    maximum = float(max(gp.max(), gm.max()))
    return {"mu": mu, "MAD": mad, "sigma": sigma, "k": k, "z_max": z_max,
            "maximum_validation": maximum, "h": max(h_min, marge * maximum),
            "h_min": h_min, "marge": marge, "n_validation": len(finis)}


def detecter_gel(analyseur, estime, segments, n_min, variation_min):
    """Exiger une mesure constante et une variation logicielle concomitante."""
    alertes = np.zeros(len(analyseur), dtype=bool)
    ancien_segment = ancienne_mesure = None
    n = 0
    bas, haut = np.inf, -np.inf
    for i, (mesure, prediction, segment) in enumerate(zip(analyseur, estime, segments, strict=True)):
        if (segment != ancien_segment or mesure != ancienne_mesure
                or not np.isfinite(mesure) or not np.isfinite(prediction)):
            n = 0
            bas, haut = np.inf, -np.inf
        if np.isfinite(mesure) and np.isfinite(prediction):
            n += 1
            bas, haut = min(bas, prediction), max(haut, prediction)
            alertes[i] = n >= n_min and haut - bas >= variation_min
        ancien_segment, ancienne_mesure = segment, mesure
    return alertes


def superviser(analyseur, estime, segments, raison_soft, p, n_gel, variation_gel, z_pic):
    """Publier selon l'état courant, en verrouillant les alarmes par segment."""
    analyseur, estime = np.asarray(analyseur, float), np.asarray(estime, float)
    segments = np.asarray(segments)
    admissible = (np.asarray(raison_soft) == "") & np.isfinite(estime)
    soft = np.where(admissible, estime, np.nan)
    z = (analyseur - soft - p["mu"]) / p["sigma"]
    gp, gm, seuil = cusum(z, segments, k=p["k"], h=p["h"], z_max=p["z_max"])
    gel = detecter_gel(analyseur, soft, segments, n_gel, variation_gel)
    valeurs = []
    verrou = ""
    absent_avant = False
    precedent = None
    for i, segment in enumerate(segments):
        if segment != precedent:
            verrou, absent_avant = "", False
        absent = not np.isfinite(analyseur[i])
        alarme = ""
        if not verrou and (gel[i] or seuil[i]):
            verrou = "gel" if gel[i] else "CUSUM"
            alarme = verrou
        pic = np.isfinite(z[i]) and abs(z[i]) > z_pic
        if absent and not absent_avant:
            alarme = "analyseur indisponible"
        cause = "analyseur indisponible" if absent else verrou or ("pic suspect" if pic else "")
        if cause:
            source = "logiciel" if admissible[i] else "aucune"
            etat = "secours" if admissible[i] else "indisponible"
            valeur = soft[i]
        else:
            source = "analyseur"
            etat = "normal" if admissible[i] else "surveillance dégradée"
            valeur = analyseur[i]
        valeurs.append((valeur, source, etat, cause, alarme))
        precedent, absent_avant = segment, absent
    tableau = pd.DataFrame(valeurs, columns=["Publié", "Source", "État", "Cause", "Alarme"])
    tableau["Motif logiciel indisponible"] = raison_soft
    tableau["CUSUM+"] = gp
    tableau["CUSUM−"] = gm
    tableau["Résidu normalisé écrêté"] = np.clip(z, -p["z_max"], p["z_max"])
    return tableau


def injecter_defaut(analyseur, scenario, debut, duree, sigma):
    """Copie de l'analyseur pour les quatre scénarios simulés du tutoriel."""
    copie = np.array(analyseur, dtype=float, copy=True)
    plage = slice(debut, debut + duree)
    if scenario == "maintenance":
        copie[plage] = np.nan
    elif scenario == "biais":
        copie[plage] += 5 * sigma
    elif scenario == "dérive":
        copie[plage] += np.linspace(0, 12 * sigma, duree)
    elif scenario == "gel":
        copie[plage] = copie[debut]
    else:
        raise ValueError(f"Scénario inconnu : {scenario}")
    return copie


def bilan_scenario(original, perturbe, resultat, debut, duree, alarmes_rejeu):
    """Mesurer sur la fenêtre injectée, en identifiant les alarmes nouvelles."""
    plage = slice(debut, debut + duree)
    alarmes = resultat["Alarme"].iloc[plage]
    nouvelles = alarmes.ne("") & alarmes.ne(alarmes_rejeu.iloc[plage])
    positions = np.flatnonzero(nouvelles)
    delai = int(positions[0]) if positions.size else None

    def rmse(signal):
        e = np.asarray(signal)[plage] - original[plage]
        finis = e[np.isfinite(e)]
        return float(np.sqrt(np.mean(finis ** 2))) if finis.size else np.nan

    return {
        "Détectée": delai is not None, "Délai (échantillons)": delai,
        "Cause de détection": alarmes.iloc[delai] if delai is not None else "",
        "RMSE publiée (ppm)": rmse(resultat["Publié"]),
        "RMSE analyseur perturbé (ppm)": rmse(perturbe),
        "Disponibilité (%)": 100 * resultat["Publié"].iloc[plage].notna().mean(),
    }
