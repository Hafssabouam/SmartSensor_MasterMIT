
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg


# ==================================================
# 1. PARAMETRES CUSUM
# ==================================================

K = 1.0
H = 20.0
Z_MAX = 3.0
N_GEL = 15


# ==================================================
# 2. CUSUM
# ==================================================

def cusum(z, k=K, h=H):
    z = np.asarray(z, dtype=float)

    gp = np.zeros(len(z))
    gm = np.zeros(len(z))
    alarme = None

    for i, valeur in enumerate(z):
        if not np.isfinite(valeur):
            continue

        gp[i] = max(0.0, (gp[i - 1] if i > 0 else 0.0) + valeur - k)
        gm[i] = max(0.0, (gm[i - 1] if i > 0 else 0.0) - valeur - k)

        if alarme is None and max(gp[i], gm[i]) > h:
            alarme = i

    return alarme, gp, gm


# ==================================================
# 3. CALIBRATION SUR LA VALIDATION
# ==================================================

def calibrer(residu_val, k=K, marge=2.5, z_max=Z_MAX):
    residu_val = np.asarray(residu_val, dtype=float)
    residu_val = residu_val[np.isfinite(residu_val)]

    if len(residu_val) == 0:
        raise ValueError("Aucun residu valide pour la calibration.")

    mu = float(np.median(residu_val))
    mad = float(np.median(np.abs(residu_val - mu)))
    sigma = 1.4826 * mad

    if sigma < 1e-12:
        sigma = float(np.std(residu_val))

    if sigma < 1e-12:
        sigma = 1e-8

    z = np.clip((residu_val - mu) / sigma, -z_max, z_max)

    _, gp, gm = cusum(z, k=k, h=float("inf"))

    maximum = max(
        float(np.max(gp)) if len(gp) else 0.0,
        float(np.max(gm)) if len(gm) else 0.0
    )

    h = max(marge * maximum, 20.0)

    return {
        "mu": mu,
        "sigma": sigma,
        "h": h,
        "k": k,
        "z_max": z_max
    }


# ==================================================
# 4. RESIDU REDUIT
# ==================================================

def residu_reduit(y_analyseur, y_soft, p):
    residu = np.asarray(y_analyseur, dtype=float) - np.asarray(
        y_soft, dtype=float
    )

    z = (residu - p["mu"]) / p["sigma"]

    return np.clip(z, -p["z_max"], p["z_max"])


# ==================================================
# 5. DETECTION DU GEL
# ==================================================

def detecter_gel(y, n_gel=N_GEL):
    y = np.asarray(y, dtype=float)

    compteur = 0
    precedente = None

    for i, valeur in enumerate(y):
        if not np.isfinite(valeur):
            compteur = 0
            precedente = None
            continue

        if precedente is not None and valeur == precedente:
            compteur += 1
        else:
            compteur = 1

        precedente = valeur

        if compteur >= n_gel:
            return i - n_gel + 1

    return None


# ==================================================
# 6. INJECTION DES PANNES
# ==================================================

def injecter_defaut(y_vrai, panne, debut, duree, amplitude):
    y = np.asarray(y_vrai, dtype=float).copy()

    fin = min(debut + duree, len(y))

    if panne == "maintenance":
        y[debut:fin] = np.nan

    elif panne == "biais":
        y[debut:fin] += amplitude

    elif panne == "derive":
        y[debut:fin] += np.linspace(
            7 * (amplitude / 12),
            amplitude,
            fin - debut
        )

    elif panne == "gel":
        if fin > debut:
            y[debut:fin] = y[debut]

    else:
        raise ValueError(f"Panne inconnue : {panne}")

    return y


# ==================================================
# 7. SUPERVISION
# ==================================================

def superviser(y_analyseur, y_soft, p):
    y_analyseur = np.asarray(y_analyseur, dtype=float)
    y_soft = np.asarray(y_soft, dtype=float)

    if len(y_analyseur) != len(y_soft):
        raise ValueError("Les deux signaux doivent avoir la meme longueur.")

    z = residu_reduit(y_analyseur, y_soft, p)

    alarme_cusum, gp, gm = cusum(
        z,
        k=p["k"],
        h=p["h"]
    )

    alarme_gel = detecter_gel(y_analyseur)

    indices_nan = np.flatnonzero(~np.isfinite(y_analyseur))
    alarme_nan = int(indices_nan[0]) if len(indices_nan) else None

    alarmes = [
        a for a in [alarme_cusum, alarme_gel, alarme_nan]
        if a is not None
    ]

    alarme = min(alarmes) if alarmes else None

    publication = y_analyseur.copy()
    mode = np.full(len(y_analyseur), "Analyseur", dtype=object)

    # Maintenance : bascule immediate vers le soft sensor.
    absents = ~np.isfinite(y_analyseur)
    publication[absents] = y_soft[absents]
    mode[absents] = "Soft sensor"

    # Pics isoles superieurs a 8 sigma.
    residu_brut = y_analyseur - y_soft
    pics = (
        np.isfinite(residu_brut)
        & (np.abs(residu_brut - p["mu"]) > 8 * p["sigma"])
    )

    publication[pics] = y_soft[pics]
    mode[pics] = "Soft sensor (pic)"

    # Apres une alarme CUSUM ou un gel :
    # bascule vers le soft sensor jusqu'a la fin.
    alarmes_durables = [
        a for a in [alarme_cusum, alarme_gel]
        if a is not None
    ]

    if alarmes_durables:
        debut_bascule = min(alarmes_durables)
        publication[debut_bascule:] = y_soft[debut_bascule:]
        mode[debut_bascule:] = "Soft sensor (alarme)"

    return {
        "alarme": alarme,
        "alarme_cusum": alarme_cusum,
        "alarme_gel": alarme_gel,
        "gp": gp,
        "gm": gm,
        "z": z,
        "publication": publication,
        "mode": mode,
        "pics": pics
    }


# ==================================================
# 8. CHARGEMENT DES SIGNAUX
# ==================================================

def charger_signaux(cible):
    fichier_pred = cfg.RESULTS_DIR / "predictions.csv"
    fichier_choix = cfg.RESULTS_DIR / "choix_modele_validation.csv"

    pred = pd.read_csv(fichier_pred)
    choix = pd.read_csv(fichier_choix)

    selection = choix[
        (choix["Cible"] == cible)
        & (choix["Retenu"] == True)
    ]

    if selection.empty:
        raise ValueError(f"Aucun modele retenu pour {cible}.")

    nom = selection.iloc[0]["Modele"]

    donnees = pred[
        (pred["Cible"] == cible)
        & (pred["Modele"] == nom)
    ].copy()

    validation = donnees[donnees["Bloc"] == "validation"].sort_values(
        "Experiment"
    )

    controle = donnees[donnees["Bloc"] == "controle"].sort_values(
        "Experiment"
    )

    if validation.empty or controle.empty:
        raise ValueError(f"Donnees validation/controle manquantes pour {cible}.")

    residu_val = (
        validation["Valeur_reelle"].to_numpy(dtype=float)
        - validation["Prediction"].to_numpy(dtype=float)
    )

    p = calibrer(residu_val)

    y_vrai = controle["Valeur_reelle"].to_numpy(dtype=float)
    y_soft = controle["Prediction"].to_numpy(dtype=float)
    exps = controle["Experiment"].to_numpy()

    return nom, p, y_vrai, y_soft, exps


# ==================================================
# 9. SUPERVISION D'UNE CIBLE
# ==================================================

def superviser_cible(cible):
    nom, p, y_vrai, y_soft, exps = charger_signaux(cible)

    resultat = superviser(y_vrai, y_soft, p)

    tableau = pd.DataFrame({
        "Experiment": exps,
        "Valeur_analyseur": y_vrai,
        "Valeur_soft_sensor": y_soft,
        "Valeur_publiee": resultat["publication"],
        "Mode": resultat["mode"],
        "CUSUM_plus": resultat["gp"],
        "CUSUM_moins": resultat["gm"],
        "Resid u_reduit": resultat["z"]
    })

    chemin = cfg.RESULTS_DIR / f"supervision_{cible}.csv"
    tableau.to_csv(chemin, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(exps, resultat["gp"], label="CUSUM positif")
    plt.plot(exps, resultat["gm"], label="CUSUM negatif")
    plt.axhline(p["h"], linestyle="--", label="Seuil h")
    plt.axhline(-p["h"], linestyle="--")

    if resultat["alarme"] is not None:
        plt.axvline(
            exps[resultat["alarme"]],
            color="red",
            linestyle=":",
            label="Alarme"
        )

    plt.title(f"Supervision CUSUM - {cible}")
    plt.xlabel("Experience")
    plt.ylabel("CUSUM")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    figure = cfg.FIGURES_DIR / f"cusum_{cible}.png"
    plt.savefig(figure, dpi=150)
    plt.close()

    print(f"\n=== SUPERVISION CUSUM : {cible} ({nom}) ===")
    print(
        f"Calibration validation : mu={p['mu']:.4f}, "
        f"sigma={p['sigma']:.4f}, h={p['h']:.2f}"
    )

    if resultat["alarme"] is None:
        print("Aucune alarme.")
    else:
        print("Alarme a l'experience :", exps[resultat["alarme"]])

    print("Fichier :", chemin)
    print("Figure :", figure)


# ==================================================
# 10. BANC D'ESSAI DES QUATRE PANNES
# ==================================================

def tester_pannes(cible):
    nom, p, y_vrai, y_soft, exps = charger_signaux(cible)

    n = len(y_vrai)
    debut = int(0.4 * n)
    duree = max(1, int(0.4 * n))
    fin = min(debut + duree, n)

    pannes = [
        ("maintenance", 0),
        ("biais", 5 * p["sigma"]),
        ("derive", 12 * p["sigma"]),
        ("gel", 0)
    ]

    # Rejeu sans panne
    nominal = superviser(y_vrai, y_soft, p)

    print(f"\n=== BANC D'ESSAI DES PANNES : {cible} ===")
    print("Calibration validation : "
          f"mu={p['mu']:.4f}, sigma={p['sigma']:.4f}, h={p['h']:.2f}")
    print("Début panne : expérience", exps[debut])
    print("Durée :", duree, "échantillons")

    if nominal["alarme"] is None:
        print("Rejeu sans panne : aucune fausse alarme")
    else:
        print("ATTENTION : alarme sans panne à l'expérience",
              exps[nominal["alarme"]])

    lignes = []

    for panne, amplitude in pannes:
        y_deg = injecter_defaut(
            y_vrai, panne, debut, duree, amplitude
        )

        resultat = superviser(y_deg, y_soft, p)
        alarme = resultat["alarme"]

        detectee = alarme is not None and alarme >= debut
        delai = float(alarme - debut) if detectee else np.nan

        fausse_alarme = (
            alarme is not None and alarme < debut
        )

        rmse_publie = float(
            np.sqrt(np.mean((y_vrai - resultat["publication"]) ** 2))
        )

        if panne == "maintenance":
            rmse_analyseur = np.nan
        else:
            rmse_analyseur = float(
                np.sqrt(np.mean((y_vrai - y_deg) ** 2))
            )

        lignes.append({
            "Scenario": panne,
            "Detectee": detectee,
            "Delai_echantillons": delai,
            "Fausse_alarme": fausse_alarme,
            "RMSE_publie": rmse_publie,
            "RMSE_analyseur_seul": rmse_analyseur
        })

    tableau = pd.DataFrame(lignes)

    print("\n=== RESULTATS DES PANNES ===")
    print(tableau.to_string(index=False))

    chemin = cfg.RESULTS_DIR / f"pannes_{cible}.csv"
    tableau.to_csv(chemin, index=False)

    print("Tableau enregistré :", chemin)


# ==================================================
# 11. COMPROMIS SUR LE SEUIL h
# ==================================================

def compromis_h(cible, valeurs_h=(5.0, 10.0, 20.0)):
    nom, p, y_vrai, y_soft, exps = charger_signaux(cible)

    n = len(y_vrai)
    debut = int(0.4 * n)
    duree = max(1, int(0.4 * n))

    pannes = [
        ("biais", 5 * p["sigma"]),
        ("derive", 12 * p["sigma"]),
        ("gel", 0)
    ]

    lignes = []

    for h in valeurs_h:
        ph = {**p, "h": h}

        nominal = superviser(y_vrai, y_soft, ph)["alarme"]

        ligne = {
            "h": h,
            "sans panne": "fausse alarme" if (
                nominal is not None and nominal < debut
            ) else ("alarme tardive" if nominal is not None else "RAS")
        }

        for panne, amplitude in pannes:
            y_deg = injecter_defaut(
                y_vrai, panne, debut, duree, amplitude
            )

            alarme = superviser(y_deg, y_soft, ph)["alarme"]

            if alarme is None:
                ligne[panne] = "non detectee"
            elif alarme < debut:
                ligne[panne] = "fausse alarme"
            else:
                ligne[panne] = f"delai {alarme - debut}"

        lignes.append(ligne)

    tableau = pd.DataFrame(lignes)

    print(f"\n=== COMPROMIS SUR h : {cible} ({nom}) ===")
    print(tableau.to_string(index=False))

    chemin = cfg.RESULTS_DIR / f"compromis_h_{cible}.csv"
    tableau.to_csv(chemin, index=False)

    print("Tableau enregistré :", chemin)


# ==================================================
# 12. LANCEMENT GENERAL
# ==================================================

def generer_supervision():
    cfg.creer_dossiers()

    for cible in cfg.CIBLES:
        superviser_cible(cible)
        tester_pannes(cible)
        compromis_h(cible)


if __name__ == "__main__":
    generer_supervision()
