"""Étape 6 : valider sur le bloc de contrôle, jamais vu pendant la conception (tutoriel, chap. 9)."""
import numpy as np
import pandas as pd


def metriques(y, y_est) -> dict:
    """R, RMSE, MAE et biais (e = y - y_est) ; les paires contenant un NaN sont ignorées."""
    y, y_est = np.asarray(y, float).ravel(), np.asarray(y_est, float).ravel()
    ok = ~(np.isnan(y) | np.isnan(y_est))
    y, y_est = y[ok], y_est[ok]
    e = y - y_est
    return {"R": float(np.corrcoef(y, y_est)[0, 1]),
            "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAE": float(np.mean(np.abs(e))),
            "biais": float(e.mean())}


def erreur_normalisee(y, y_est, sigma) -> float:
    """Erreur de plusieurs sorties ramenée à une seule note : racine de la moyenne des (RMSE_g / sigma_g)^2.

    Chaque gaz est exprimé en écarts-types de l'apprentissage, pour que le CO (mg/m3) et le NOx (ppb)
    pèsent pareil. Sert à choisir le nombre de neurones et le modèle sur la VALIDATION.
    """
    e = (np.asarray(y, float) - np.asarray(y_est, float)) / np.asarray(sigma, float)
    return float(np.sqrt(np.nanmean(e ** 2)))


def autocorrelation(e, retard: int) -> float:
    e = np.asarray(e, float) - np.mean(e)
    return float(np.sum(e[:-retard] * e[retard:]) / np.sum(e ** 2)) if retard else 1.0


def rappel_pics(y, y_est, quantile=0.95, tolerance=3) -> float:
    """Part des pics réels (top 5 %) que l'estimation signale aussi, à ± tolerance près."""
    y, y_est = np.asarray(y, float), np.asarray(y_est, float)
    seuil = np.quantile(y, quantile)
    signale = np.convolve(y_est > seuil, np.ones(2 * tolerance + 1), mode="same") > 0
    return float(np.mean(signale[y > seuil]))


def verdict(m: dict, m_ref: dict, sigma_y: float, crit: dict, nom_ref: str = "linéaire") -> pd.DataFrame:
    """Tableau critère / valeur / exigence / verdict, à recopier dans le rapport."""
    lignes = [
        ("R sur le bloc de contrôle", m["R"], f">= {crit['R_min']}", m["R"] >= crit["R_min"]),
        ("RMSE", m["RMSE"], f"<= {crit['RMSE_max']}", m["RMSE"] <= crit["RMSE_max"]),
        (f"Gain RMSE vs {nom_ref}", m_ref["RMSE"] / m["RMSE"], f">= {crit['gain_min']}",
         m_ref["RMSE"] / m["RMSE"] >= crit["gain_min"]),
        ("|biais| / écart-type de y", abs(m["biais"]) / sigma_y, f"<= {crit['biais_max']}",
         abs(m["biais"]) / sigma_y <= crit["biais_max"]),
    ]
    return pd.DataFrame(lignes, columns=["critere", "valeur", "exigence", "ok"])


def essai_sensibilite(modele, R_ref: pd.DataFrame, colonnes_R, capteur: str, delta: float,
                      indice_sortie: int, signe_attendu: int) -> dict:
    """Remplace l'essai en échelon du tutoriel (qui exige le simulateur, absent ici).

    On part d'un point médian de l'apprentissage et on augmente UN capteur de `delta`
    (un écart-type) : le gain du modèle doit avoir le signe physique attendu.
    Limite : les autres entrées restent figées, alors que dans la réalité elles bougent ensemble ;
    c'est un test de bon sens, pas une mesure sur site.
    """
    u0 = R_ref.median()
    u1 = u0.copy()
    u1[f"{capteur}(k-0)"] += delta
    U = pd.DataFrame([u0, u1])[list(colonnes_R)]
    est = np.asarray(modele.predict(U), float).reshape(2, -1)[:, indice_sortie]
    gain = float(est[1] - est[0])
    return {"gain_modele": gain, "signe_attendu": int(signe_attendu), "ok": bool(gain * signe_attendu > 0)}
