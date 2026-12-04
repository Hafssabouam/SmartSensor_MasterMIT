"""Contrôles du classeur et tests unitaires du nettoyage."""

import argparse
import json
import re
from urllib.parse import unquote

import numpy as np
import pandas as pd
from PIL import Image

import config as cfg
import pretraitement as pt
import regresseurs as rg
import validation as va
import supervision as sv
from chargement import audit_colonnes, audit_temps, charger_donnees, resume_partitions
from modeles import Lineaire, MLP
from rapport import NB_FIGURES
from threadpoolctl import threadpool_limits


def exiger(condition, message, etape=1):
    if not condition:
        raise SystemExit(f"Étape {etape} : ÉCHEC — {message}")


def etape1():
    donnees = charger_donnees()
    exiger(donnees.shape == (19_708, 23), f"Dimensions inattendues : {donnees.shape}")
    exiger(tuple(donnees.columns) == cfg.COLONNES_ATTENDUES, "Schéma de la feuille inattendu")
    exiger(len(cfg.ENTREES_PRINCIPALES) == len(set(cfg.ENTREES_PRINCIPALES)) == 14,
           "Les 14 résistances distinctes sont requises")
    exiger(cfg.CIBLE == "CO (ppm)" and cfg.CIBLE not in cfg.ENTREES_PRINCIPALES,
           "La cible CO mesurée doit rester hors des entrées principales")

    audit = audit_colonnes(donnees)
    mesures = list(cfg.COLONNES_NUMERIQUES)
    exiger(not audit.loc[mesures, ["non_numeriques", "infinies", "sentinelle_-9999"]].any().any(),
           "Valeur numérique invalide ou sentinelle détectée")
    exiger(not audit["manquantes"].any(), "Valeurs manquantes détectées")
    exiger(not donnees.duplicated().any(), "Lignes dupliquées détectées")

    temps = audit_temps(donnees)
    exiger(not any(temps[cle] for cle in (
        "horodatages_invalides", "horodatages_non_croissants", "horodatages_dupliques",
        "jours_invalides", "temps_experience_non_croissant",
    )), "Horodatage ou temps d'expérience invalide")
    pas = temps["ecarts_internes"].median()
    exiger(abs(pas - cfg.PAS_NOMINAL_S) <= cfg.TOLERANCE_PAS_S,
           f"Pas médian incompatible avec la cadence nominale : {pas:.3f} s")
    print(f"Cadence médiane : {pas:.3f} s, ruptures internes : {len(temps['ruptures_internes'])}")

    etiquettes = donnees[cfg.PARTITION]
    blocs = tuple(etiquettes[etiquettes.ne(etiquettes.shift()).fillna(True)])
    exiger(blocs == cfg.PARTITIONS, f"Ordre ou continuité des partitions incorrects : {blocs}")
    resume = resume_partitions(donnees)
    exiger(tuple(resume["lignes"]) == (13_795, 2_956, 2_957),
           "Effectifs différents de ceux du découpage fourni")
    print("Étape 1 : OK")
    return donnees


def etape2(donnees):
    x = np.r_[np.tile([-1., 0., 1., 0.], 20), np.full(20, 100.)]
    exiger(pt.hampel(x).sum() == 20 and pt.regle_3sigma(x).sum() == 0,
           "Masquage des pics à 20 %", etape=2)
    x = np.tile([-1., 0., 1., 0.], 21)
    x[40] = 50
    exiger(np.flatnonzero(pt.hampel_glissant(x)).tolist() == [40],
           "Détection du pic isolé", etape=2)

    trous = pd.DataFrame({"X": [np.nan, 0, np.nan, 2, np.nan, np.nan, 5,
                               np.nan, np.nan, np.nan, 9, *([np.nan] * 4), 14, np.nan]})
    repare = pt.reparer(trous)
    exiger(np.allclose(repare["X"], [np.nan, *range(10), *([np.nan] * 4), 14, np.nan],
                       equal_nan=True),
           "Réparer exclusivement les trous intérieurs de 1 à 3 points", etape=2)

    exemple = pd.DataFrame({
        cfg.HORODATAGE: pd.date_range("2000-01-01", periods=6, freq="min"),
        cfg.JOUR: ["a", "a", "b", "b", "b", "b"],
        cfg.PARTITION: ["Train", "Train", "Train", "Train", "Validation", "Validation"],
        "X": [1, -9999, -9999, 4, -9999, 6],
        cfg.CIBLE: [0, 1, np.nan, 2, 3, 4],
    })
    segments = pt.segments_continus(exemple)
    propre, bilan = pt.nettoyer(exemple[["X", cfg.CIBLE]], segments)
    exiger(segments.tolist() == [1, 1, 2, 2, 3, 3]
           and propre["X"].isna().sum() == 3 and bilan.at["X", "Réparées"] == 0
           and propre[cfg.CIBLE].equals(exemple[cfg.CIBLE]),
           "Frontières, invalidités et protection du CO", etape=2)
    cas_local = pd.DataFrame({"X": np.r_[np.ones(5), np.full(25, 100.)]})
    blocs = pd.Series(np.repeat([1, 2], [5, 25]))
    masque = pt.comparer_detecteurs(cas_local, blocs)["Hampel glissant"]
    exiger(pt.hampel_glissant(cas_local["X"]).any() and not masque.any().any(),
           "Fenêtre glissante bornée par segment", etape=2)

    colonnes = [cfg.CIBLE, *cfg.ENTREES_PRINCIPALES, *cfg.ENTREES_COMPLEMENTAIRES]
    propre, bilan = pt.nettoyer(donnees[colonnes], pt.segments_continus(donnees))
    exiger(propre.equals(donnees[colonnes]) and not bilan.any().any(),
           "Conservation des mesures du classeur", etape=2)
    print("Étape 2 : OK")


def etape3(donnees):
    X = donnees.loc[:, cfg.ENTREES_PRINCIPALES]
    cible = donnees[cfg.CIBLE]
    segments = pt.segments_continus(donnees)
    R, y = rg.aligner(rg.construire_regresseurs(X, cfg.RETARDS_REFERENCE, segments), cible)
    noms = [f"{col}(k-0)" for col in X.columns]
    exiger(R.columns.tolist() == noms and R.set_axis(X.columns, axis=1).equals(X)
           and y.equals(cible), "Matrice statique ou alignement de la cible incorrect", etape=3)
    blocs = rg.decouper_chrono(R.index, donnees[cfg.PARTITION])
    exiger(tuple(map(len, blocs.values())) == (13_795, 2_956, 2_957),
           "Le découpage original doit être conservé au retard zéro", etape=3)

    capteur = X.columns[0]
    R1 = rg.construire_regresseurs(X, {capteur: (1,)}, segments)
    debut = segments.ne(segments.shift()).fillna(True)
    attendu = X[capteur].shift().mask(debut)
    exiger(R1.iloc[:, 0].equals(attendu) and debut.sum() == 15,
           "Décalage interdit aux frontières", etape=3)
    R1, y1 = rg.aligner(R1, cible)
    exiger(R1.index.equals(y1.index) and R1.index.equals(X.index[~debut]),
           "Alignement après perte des premières observations", etape=3)
    train = blocs["Train"]
    r = rg.correlation_croisee(X.loc[train, capteur], cible.loc[train], segments.loc[train])
    exiger(len(r) == 16 and np.isclose(r.loc[0], X.loc[train, capteur].corr(cible.loc[train])),
           "Corrélation croisée ou sens du retard incorrect", etape=3)
    for entrees, retards in ((X, {capteur: (-1,)}),
                             (cible.to_frame(), {cfg.CIBLE: (0,)})):
        try:
            rg.construire_regresseurs(entrees, retards, segments)
        except ValueError:
            continue
        exiger(False, "Retard négatif ou cible en entrée accepté", etape=3)
    print("Étape 3 : OK")


def etape4():
    # Point de contrôle du chapitre 7, avec deux entrées indépendantes.
    X = np.array([[0, 0], [1, 0], [0, 1], [2, 3]], dtype=float)
    y = 2 + 3 * X[:, 0] - X[:, 1]
    modele = Lineaire().fit(X, y)
    exiger(np.allclose(modele.coef, [2, 3, -1]) and modele.n_parametres == 3
           and np.allclose(modele.predict(X), y),
           "Coefficients, constante ou prédictions des moindres carrés", etape=4)
    m = va.metriques([1, 2, 3], [0, 1, 2])
    exiger(np.allclose(list(m.values()), [1, -0.5, 1, 1, 1]),
           "Définitions de R, R², RMSE, MAE ou biais", etape=4)
    print("Étape 4 : OK")


def etape5():
    # Cas synthétique du tutoriel, utilisé uniquement comme test unitaire.
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, (1500, 1))
    y = np.sin(2 * X[:, 0]) + rng.normal(0, 0.05, len(X))
    a, v, c = slice(0, 900), slice(900, 1200), slice(1200, 1500)
    with threadpool_limits(limits=1, user_api="blas"):
        mlp = MLP(10, cfg.GRAINE_MLP, cfg.EPOQUES_MLP, cfg.PATIENCE_MLP).fit(X[a], y[a], X[v], y[v])
    lin = Lineaire().fit(X[a], y[a])
    rmse_mlp = va.metriques(y[c], mlp.predict(X[c]))["RMSE (ppm)"]
    rmse_lin = va.metriques(y[c], lin.predict(X[c]))["RMSE (ppm)"]
    exiger(rmse_mlp < 0.5 * rmse_lin, "Le MLP doit diviser la RMSE sinusoïdale par deux", etape=5)
    historique = np.asarray(mlp.historique)
    mse_restauree = np.mean(((mlp.predict(X[v]) - y[v]) / mlp.sy.scale_[0]) ** 2)
    exiger(mlp.meilleure_epoque == historique[:, 1].argmin() + 1
           and np.isclose(mse_restauree, historique[:, 1].min())
           and np.allclose(mlp.sx.mean_, X[a].mean(axis=0))
           and np.allclose(mlp.sy.mean_, y[a].mean())
           and not mlp.reseau.early_stopping,
           "Normalisation Train ou restauration de la meilleure époque incorrecte", etape=5)
    print("Étape 5 : OK")


def etape6():
    m = va.metriques([30, 35, 40], [31, 33, 41])
    exiger(round(m["MAE (ppm)"], 2) == 1.33 and round(m["RMSE (ppm)"], 2) == 1.41,
           "Exercice MAE et RMSE du tutoriel", etape=6)
    segments = pd.Series([1, 1, 2, 2])
    y = pd.Series([0, 20, 0, 20])
    estimation = pd.Series([0, 0, 20, 0])
    rappel = va.rappel_niveaux_eleves(y, estimation, segments, 20, 3)
    absent = va.rappel_niveaux_eleves(y * 0, estimation, segments, 20, 3)
    exiger(rappel == (0.5, 1, 2) and np.isnan(absent[0]) and absent[1:] == (0, 0),
           "Rappel inclusif, frontières ou absence de référence", etape=6)
    rho = va.autocorrelation(pd.Series([1, 2, -1, -2]), segments, 1)
    exiger(np.isclose(rho, 0.4), "Autocorrélation intra-segment", etape=6)
    print("Étape 6 : OK")


def etape7():
    z = np.r_[np.zeros(10), np.full(30, 2.0)]
    _, _, alarmes = sv.cusum(z, np.zeros(len(z)), h=20)
    _, _, nominal = sv.cusum(np.zeros(len(z)), np.zeros(len(z)), h=20)
    exiger(np.flatnonzero(alarmes)[0] - 10 < 25 and not nominal.any(),
           "Contrôle CUSUM du tutoriel", etape=7)
    gp, _, _ = sv.cusum([10, 10, 10, np.nan, 10], [0, 0, 1, 1, 1], h=20)
    exiger(np.array_equal(gp, [2, 4, 2, 0, 2]), "Écrêtage et remise à zéro CUSUM", etape=7)
    calibration = sv.calibrer([-2, -1, 0, 1, 2], np.zeros(5))
    exiger(np.isclose(calibration["sigma"], 1.4826) and calibration["h"] == 20,
           "Calibration robuste et plancher h", etape=7)
    analyseur = np.zeros(50)
    estimation = np.linspace(0, 3, 50)
    gel = sv.detecter_gel(analyseur, estimation, np.zeros(50), 45, 2.22)
    coupure = sv.detecter_gel(analyseur, estimation, np.repeat([0, 1], 25), 45, 2.22)
    stable = sv.detecter_gel(analyseur, analyseur, np.zeros(50), 45, 2.22)
    exiger(np.flatnonzero(gel)[0] == 44 and not coupure.any() and not stable.any(),
           "Gel corroboré et respect des frontières", etape=7)
    sorti = sv.superviser([1, np.nan, np.nan, 30, 1], [1, 2, 2, 1, 1], np.zeros(5),
                          ["", "", "hors domaine", "", ""],
                          {"mu": 0, "sigma": 1, "k": 1, "h": 20, "z_max": 3}, 45, 2.22, 8)
    exiger(sorti["Source"].tolist() == ["analyseur", "logiciel", "aucune", "logiciel", "analyseur"]
           and sorti["Cause"].iloc[3] == "pic suspect" and sorti["Alarme"].ne("").sum() == 1,
           "Publication, indisponibilité ou traitement du pic", etape=7)
    print("Étape 7 : OK")


def etape8():
    dossier = cfg.DOSSIER_ETAPE8
    rapport = (dossier / "rapport.md").read_text(encoding="utf-8")
    bilan = json.loads((dossier / "metriques.json").read_text(encoding="utf-8"))
    robustesse = pd.read_csv(dossier / "robustesse_validation.csv", sep=";")
    rmse = robustesse["RMSE (ppm)"]
    synthese = bilan["robustesse_validation"]["statistiques"]
    statistiques = [rmse.mean(), rmse.min(), rmse.max(), rmse.std(ddof=0)]
    exiger(tuple(robustesse["Graine"]) == cfg.GRAINES_ROBUSTESSE
           and np.allclose(list(synthese.values()), statistiques), "Synthèse de robustesse", etape=8)
    crit = bilan["test"]["criteres"]
    seuils = [cfg.CRITERES_CO[k] for k in ("R_min", "RMSE_max_ppm", "gain_min", "biais_relatif_max")]
    verdict = "OK" if all(item["Verdict"] == "OK" for item in crit) else "NON OK"
    exiger([item["Seuil"] for item in crit] == seuils and bilan["verdict_pedagogique"] == verdict
           and bilan["mlp"]["hyperparametres"]["random_state"] == cfg.GRAINE_MLP
           and "20 ppm" in rapport, "Critères, modèle officiel ou limites du rapport", etape=8)

    liens = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", rapport)
    attendus = {
        image.resolve() for i in range(1, 9)
        for image in getattr(cfg, f"DOSSIER_ETAPE{i}").glob("*.png")
    }
    images = {(dossier / unquote(lien)).resolve() for lien in liens}
    exiger(len(liens) == len(attendus) == sum(NB_FIGURES) and images == attendus,
           "Inventaire ou liens relatifs des graphiques du rapport", etape=8)
    for chemin in images:
        with Image.open(chemin) as image:
            image.verify()
    exiger(len(re.findall(r"^## [1-8]\. ", rapport, re.MULTILINE)) == 8,
           "Les huit étapes doivent figurer dans le rapport", etape=8)
    print(f"Étape 8 : OK ({len(images)} graphiques vérifiés)")


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("etape", type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8])
    args = analyseur.parse_args()
    donnees = etape1()
    if args.etape >= 2:
        etape2(donnees)
    if args.etape >= 3:
        etape3(donnees)
    if args.etape >= 4:
        etape4()
    if args.etape >= 5:
        etape5()
    if args.etape >= 6:
        etape6()
    if args.etape >= 7:
        etape7()
    if args.etape >= 8:
        etape8()
