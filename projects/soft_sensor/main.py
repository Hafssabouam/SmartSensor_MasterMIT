"""Point d'entrée du projet, jusqu'à l'étape 8 du tutoriel."""

import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import config as cfg
import figures
import pretraitement as pt
import regresseurs as rg
import validation as va
import supervision as sv
from rapport import ecrire_rapport
from modeles import Lineaire, MLP
from chargement import audit_colonnes, audit_temps, charger_donnees, resume_partitions


def etapes_1_a_4():
    print("=== ÉTAPE 1 — Chargement et exploration ===")
    donnees = charger_donnees()
    apprentissage = donnees.loc[donnees[cfg.PARTITION].eq("Train")]
    print(f"Projet : {cfg.PROCEDE}")
    print(f"Feuille {cfg.FEUILLE_DONNEES} : {len(donnees)} lignes × {len(donnees.columns)} colonnes")
    print(f"Cible : {cfg.CIBLE}")
    print(f"Entrées principales : {', '.join(cfg.ENTREES_PRINCIPALES)}")
    print("\nColonnes et types après lecture :")
    print(donnees.dtypes.to_string())

    print("\nStatistiques descriptives numériques — apprentissage uniquement :")
    print(apprentissage.loc[:, cfg.COLONNES_NUMERIQUES].describe().T.round(3).to_string())

    print("\nIntégrité sur le classeur complet — décomptes par colonne :")
    print(audit_colonnes(donnees).to_string(na_rep="—"))
    print(f"Doublons de ligne (occurrences supplémentaires) : {donnees.duplicated().sum()}")

    temps = audit_temps(donnees)
    print("\nHorodatages et cadence — écarts entre lignes consécutives :")
    for cle in (
        "horodatages_invalides", "horodatages_non_croissants", "horodatages_dupliques",
        "jours_invalides", "temps_experience_non_croissant", "changements_experience",
    ):
        print(f"  {cle.replace('_', ' ')} : {temps[cle]}")
    pas = temps["ecarts_internes"]
    bas = cfg.PAS_NOMINAL_S - cfg.TOLERANCE_PAS_S
    haut = cfg.PAS_NOMINAL_S + cfg.TOLERANCE_PAS_S
    print(f"  Pas nominal : {cfg.PAS_NOMINAL_S} s ({1 / cfg.PAS_NOMINAL_S:.5f} Hz)")
    print("  Écarts internes à une expérience (s) :")
    print(pas.describe(percentiles=[0.01, 0.5, 0.99]).round(3).to_string())
    mediane = pas.median()
    if mediane > 0:
        print(f"  Fréquence estimée à partir du pas médian : {1 / mediane:.5f} Hz")
    bascules = temps["ecarts_entre_experiences"]
    print(f"  Écarts aux changements d'expérience (s) : min {bascules.min():.3f}, max {bascules.max():.3f}")
    print(f"  Intervalles internes courts (< {bas:g} s) : {len(temps['ecarts_courts'])}")
    ruptures = temps["ruptures_internes"]
    print(f"  Ruptures internes (> {haut:g} s) : {len(ruptures)}")
    if not ruptures.empty:
        print(f"  Plus grande rupture interne : {ruptures.max():.3f} s")
        print("  Horodatages à la reprise (jusqu'à cinq ruptures, par durée décroissante) :")
        for index, secondes in ruptures.nlargest(5).items():
            print(f"    {donnees.at[index, cfg.HORODATAGE]} : {secondes:.3f} s")
    duree = donnees[cfg.HORODATAGE].max() - donnees[cfg.HORODATAGE].min()
    print(f"  Étendue de l'historique : {duree.total_seconds() / 3600:.2f} h, interruptions comprises")

    print("\nPartitions fournies :")
    print(resume_partitions(donnees).to_string(float_format=lambda valeur: f"{valeur:.2f}"))

    mesures = (cfg.CIBLE, *cfg.ENTREES_PRINCIPALES, *cfg.ENTREES_COMPLEMENTAIRES)
    matrice = apprentissage.loc[:, mesures].corr()
    print("\nCorrélations avec le CO — apprentissage uniquement :")
    print(matrice[cfg.CIBLE].drop(cfg.CIBLE).round(3).to_string())

    cfg.DOSSIER_ETAPE1.mkdir(parents=True, exist_ok=True)
    figures.evolution(apprentissage, cfg.DOSSIER_ETAPE1 / "01_evolution_temporelle.png")
    figures.histogrammes(apprentissage, cfg.DOSSIER_ETAPE1 / "02_histogrammes.png")
    figures.correlations(matrice, cfg.DOSSIER_ETAPE1 / "03_correlations.png")
    print(f"\nGraphiques enregistrés dans {cfg.DOSSIER_ETAPE1}")


    propres = etape2(donnees, apprentissage)
    R, y, blocs, segments = etape3(donnees, propres)
    etape4(donnees, R, y, blocs, segments)


def etape2(donnees, apprentissage):
    print("\n=== ÉTAPE 2 — Nettoyage de l'historique ===")
    colonnes = [cfg.CIBLE, *cfg.ENTREES_PRINCIPALES, cfg.DEBIT]
    segments = pt.segments_continus(donnees)
    segments_train = segments.loc[apprentissage.index]
    masques = pt.comparer_detecteurs(apprentissage[colonnes], segments_train)
    signales = pd.DataFrame({nom: masque.sum() for nom, masque in masques.items()})

    dossier = cfg.DOSSIER_ETAPE2
    dossier.mkdir(parents=True, exist_ok=True)
    figures.comparaison_detecteurs(apprentissage, segments_train, masques,
                                   dossier / "01_comparaison_detecteurs.png")
    figures.contexte_alertes(apprentissage, segments_train, masques["Hampel glissant"],
                            dossier / "02_contexte_alertes.png")
    figures.contexte_debit_nul(apprentissage, segments_train, dossier / "03_debit_nul.png")

    # La revue Train a relié les alertes locales à des variations conjointes en fin d'expérience.
    mesures = [cfg.CIBLE, *cfg.ENTREES_PRINCIPALES, *cfg.ENTREES_COMPLEMENTAIRES]
    tableaux = {}
    mesures_propres = []
    for partition, bloc in donnees.groupby(cfg.PARTITION, sort=False):
        propre, bilan = pt.nettoyer(bloc[mesures], segments.loc[bloc.index])
        tableaux[partition] = bilan
        mesures_propres.append(propre)
        if partition == "Train":
            figures.avant_apres(apprentissage, propre, segments_train, colonnes,
                                dossier / "04_avant_apres.png")

    recap = signales.join(tableaux["Train"])
    recap.index.name = "Variable"
    recap.to_csv(dossier / "bilan_train.csv", sep=";", encoding="utf-8-sig")
    print(f"Seuils de diagnostic Train : k = {cfg.SEUIL_GLOBAL:g} (globaux), "
          f"k = {cfg.SEUIL_HAMPEL_GLISSANT:g} et {cfg.FENETRE_HAMPEL} points (glissant).")
    print("Signalements et nettoyage sur Train :")
    print(recap.to_string())
    print("\nBilan par partition sur les mesures, entrées complémentaires incluses :")
    print(pd.DataFrame({nom: bilan.sum() for nom, bilan in tableaux.items()}).T.to_string())
    zeros = apprentissage.loc[apprentissage[cfg.DEBIT].eq(0), [cfg.HORODATAGE, cfg.JOUR, cfg.CIBLE]]
    print("\nDébit nul observé sur Train, conservé :")
    print(zeros.to_string(index=False))
    print(f"\nRésultats enregistrés dans {dossier}")
    return pd.concat(mesures_propres).reindex(donnees.index)


def etape3(donnees, propres):
    print("\n=== ÉTAPE 3 — Régresseurs et découpage chronologique ===")
    segments = pt.segments_continus(donnees)
    X = propres.loc[:, cfg.ENTREES_PRINCIPALES]
    cible = propres[cfg.CIBLE]
    R, y = rg.aligner(rg.construire_regresseurs(X, cfg.RETARDS_REFERENCE, segments), cible)
    blocs = rg.decouper_chrono(R.index, donnees[cfg.PARTITION])
    train = blocs["Train"]

    croisees = pd.DataFrame({
        nom: rg.correlation_croisee(X.loc[train, nom], y.loc[train], segments.loc[train],
                                  d_max=cfg.RETARD_MAX_ETUDE)
        for nom in cfg.ENTREES_PRINCIPALES
    })
    classement = rg.correlations(R.loc[train], y.loc[train])
    maxima = pd.DataFrame({
        "r à d=0": croisees.loc[0],
        "Retard du max |r|": croisees.abs().idxmax(),
    })
    maxima["r au maximum"] = [
        croisees.at[retard, nom] for nom, retard in maxima["Retard du max |r|"].items()
    ]

    # Compter les lignes perdues au démarrage de chaque segment, indépendamment des mesures.
    debut_segment = segments.groupby(segments, sort=False).cumcount()
    pertes = pd.DataFrame({
        nom: [int(debut_segment.loc[index].lt(d).sum())
              for d in range(cfg.RETARD_MAX_ETUDE + 1)]
        for nom, index in blocs.items()
    }, index=croisees.index)
    print(f"Référence statique : X {R.shape}, y {y.shape}")
    for nom, index in blocs.items():
        origine = int(donnees[cfg.PARTITION].eq(nom).sum())
        print(f"  {nom}: X ({len(index)}, {R.shape[1]}), y ({len(index)},), "
              f"pertes après alignement {origine - len(index)}")
    print("\nMaximum de |r| par capteur — Train :")
    print(maxima.round(4).to_string())
    print("\nClassement à retard zéro — Train :")
    print(classement.round(4).to_string())
    print("\nPertes structurelles si un retard maximal d est exigé :")
    print(pertes.loc[[0, 1, cfg.RETARD_MAX_ETUDE]].to_string())

    dossier = cfg.DOSSIER_ETAPE3
    dossier.mkdir(parents=True, exist_ok=True)
    figures.courbes_retards(croisees, dossier / "01_correlations_croisees.png")
    figures.classement_regresseurs(classement, dossier / "02_classement_regresseurs.png")
    croisees.to_csv(dossier / "correlations_croisees_train.csv", sep=";", encoding="utf-8-sig")
    pertes.to_csv(dossier / "pertes_par_retard.csv", sep=";", encoding="utf-8-sig")
    print(f"\nRésultats enregistrés dans {dossier}")
    return R, y, blocs, segments


def etape4(donnees, R, y, blocs, segments):
    print("\n=== ÉTAPE 4 — Modèle linéaire de référence ===")
    X_train = R.loc[blocs["Train"]]
    modele = Lineaire().fit(X_train, y.loc[X_train.index])
    coefficients = pd.Series(modele.coef, index=["Constante", *R.columns], name="Coefficient")
    coefficients.index.name = "Terme"
    print(f"{modele.n_parametres} paramètres, rang de la matrice avec constante : {modele.rang}")
    print(coefficients.round(6).to_string())

    correlations = X_train.corr().abs()
    triangle = np.triu(np.ones(correlations.shape, dtype=bool), k=1)
    paires = correlations.where(triangle).stack().sort_values(ascending=False)
    conditionnement = np.linalg.cond((X_train - X_train.mean()) / X_train.std(ddof=0))
    print(f"\nConditionnement des entrées centrées et réduites, Train : {conditionnement:.2f}")
    print("|r| entre résistances, cinq plus fortes paires :")
    print(paires.head().round(6).to_string())

    predictions = {}
    resultats = {}
    for nom in ("Train", "Validation"):
        index = blocs[nom]
        estime = modele.predict(R.loc[index])
        mesure = y.loc[index]
        negatives = estime < 0
        resultats[nom] = {
            **va.metriques(mesure, estime),
            "Effectif": len(index),
            "Prédictions négatives": int(negatives.sum()),
            "Prédictions négatives (%)": 100 * negatives.mean(),
            "CO estimé min (ppm)": estime.min(),
            "CO estimé max (ppm)": estime.max(),
        }
        predictions[nom] = pd.DataFrame({
            cfg.HORODATAGE: donnees.loc[index, cfg.HORODATAGE],
            "Segment": segments.loc[index],
            "Mesuré": mesure,
            "Estimé": estime,
            "Résidu": mesure - estime,
        })
    bilan = pd.DataFrame.from_dict(resultats, orient="index").rename_axis("Partition")
    print("\nPerformances et étendue des prédictions (résidu = mesuré − estimé) :")
    print(bilan.round(5).to_string())

    dossier = cfg.DOSSIER_ETAPE4
    dossier.mkdir(parents=True, exist_ok=True)
    np.savez(dossier / "modele_lineaire.npz", coef=modele.coef,
             regresseurs=np.asarray(R.columns, dtype=str))
    coefficients.to_csv(dossier / "coefficients.csv", sep=";", encoding="utf-8-sig")
    bilan.to_csv(dossier / "metriques.csv", sep=";", encoding="utf-8-sig")
    figures.suivi_lineaire(predictions, dossier / "01_co_mesure_estime.png",
                          dossier / "03_residus.png")
    figures.dispersion_lineaire(predictions, dossier / "02_nuage_mesure_estime.png")
    figures.coefficients_lineaires(coefficients, dossier / "04_coefficients.png")
    print(f"\nRésultats enregistrés dans {dossier}")


def etape5():
    print("=== ÉTAPE 5 — MLP avec arrêt anticipé ===", flush=True)
    donnees = charger_donnees()
    donnees = donnees.loc[donnees[cfg.PARTITION].isin(("Train", "Validation"))]
    segments = pt.segments_continus(donnees)
    mesures, _ = pt.nettoyer(donnees[[*cfg.ENTREES_PRINCIPALES, cfg.CIBLE]], segments)
    X = mesures.loc[:, cfg.ENTREES_PRINCIPALES]
    R, y = rg.aligner(rg.construire_regresseurs(X, cfg.RETARDS_REFERENCE, segments), mesures[cfg.CIBLE])
    blocs = rg.decouper_chrono(R.index, donnees[cfg.PARTITION])
    train, val = blocs["Train"], blocs["Validation"]
    if (len(train), len(val)) != (13_795, 2_956):
        raise ValueError("Les effectifs alignés diffèrent du découpage statique validé.")
    with np.load(cfg.DOSSIER_ETAPE4 / "modele_lineaire.npz", allow_pickle=False) as archive:
        if list(archive["regresseurs"]) != list(R.columns):
            raise ValueError("Les régresseurs diffèrent de la référence linéaire validée.")
        lineaire = Lineaire()
        lineaire.coef = archive["coef"]

    architectures = {}
    courbes = {}
    meilleur_rmse = np.inf
    with threadpool_limits(limits=1, user_api="blas"):
        for taille in cfg.TAILLES_MLP:
            modele = MLP(taille, cfg.GRAINE_MLP, cfg.EPOQUES_MLP, cfg.PATIENCE_MLP)
            modele.fit(R.loc[train], y.loc[train], R.loc[val], y.loc[val])
            scores = va.metriques(y.loc[val], modele.predict(R.loc[val]))
            rmse = scores["RMSE (ppm)"]
            architectures[taille] = {
                **scores, "Paramètres": modele.n_parametres,
                "Meilleure époque": modele.meilleure_epoque, "Époques exécutées": len(modele.historique),
            }
            courbe = pd.DataFrame(np.sqrt(modele.historique) * modele.sy.scale_[0],
                                  columns=["Train", "Validation"])
            courbe.index = pd.RangeIndex(1, len(courbe) + 1, name="Époque")
            courbes[taille] = courbe
            if rmse < meilleur_rmse:
                meilleur_rmse, mlp = rmse, modele
            print(f"{taille:2d} neurones : RMSE Validation {rmse:.5f} ppm, meilleure époque "
                  f"{modele.meilleure_epoque}/{len(courbe)}", flush=True)

    predictions = {}
    scores = {}
    for nom, modele in (("Linéaire", lineaire), ("MLP", mlp)):
        for partition, index in (("Train", train), ("Validation", val)):
            mesure, estime = y.loc[index], modele.predict(R.loc[index])
            scores[nom, partition] = {
                **va.metriques(mesure, estime),
                "Prédictions négatives": int((estime < 0).sum()),
                "Prédictions négatives (%)": 100 * (estime < 0).mean(),
                "CO estimé min (ppm)": estime.min(),
            }
            if nom == "MLP":
                predictions[partition] = pd.DataFrame({
                    cfg.HORODATAGE: donnees.loc[index, cfg.HORODATAGE],
                    "Segment": segments.loc[index], "Mesuré": mesure, "Estimé": estime,
                    "Résidu": mesure - estime,
                })
    bilan = pd.DataFrame.from_dict(scores, orient="index")
    bilan.index = pd.MultiIndex.from_tuples(bilan.index, names=["Modèle", "Partition"])
    gain = (100 * (1 - bilan.loc["MLP", "RMSE (ppm)"] / bilan.loc["Linéaire", "RMSE (ppm)"]))
    bilan["Réduction RMSE (%)"] = gain.reindex(bilan.index, level="Partition").where(
        bilan.index.get_level_values("Modèle") == "MLP"
    )
    grille = pd.DataFrame.from_dict(architectures, orient="index").rename_axis("Neurones")
    dossier = cfg.DOSSIER_ETAPE5
    dossier.mkdir(parents=True, exist_ok=True)
    grille.to_csv(dossier / "architectures_validation.csv", sep=";", encoding="utf-8-sig")
    bilan.to_csv(dossier / "metriques.csv", sep=";", encoding="utf-8-sig")
    pd.concat(courbes, names=["Neurones"]).to_csv(
        dossier / "courbes_apprentissage.csv", sep=";", encoding="utf-8-sig"
    )
    joblib.dump({"modele": mlp, "regresseurs": list(R.columns)}, dossier / "modele_mlp.joblib")
    hyperparametres = {
        **mlp.reseau.get_params(), "epoques_max": mlp.epoques_max, "patience": mlp.patience,
        "seuil_patience_mse_normalisee": mlp.seuil_patience,
        "meilleure_epoque": mlp.meilleure_epoque, "epoques_executees": len(mlp.historique),
        "parametres_ajustes": mlp.n_parametres, "tailles_comparees": cfg.TAILLES_MLP,
    }
    (dossier / "hyperparametres.json").write_text(json.dumps(hyperparametres, indent=2), encoding="utf-8")
    figures.apprentissage_mlp(courbes[mlp.cachees], mlp.meilleure_epoque,
                              dossier / "01_courbes_apprentissage.png")
    figures.architectures_mlp(grille, dossier / "02_architectures.png")
    figures.suivi_lineaire(predictions, dossier / "03_co_mesure_estime.png",
                          dossier / "05_residus.png", modele="MLP")
    figures.dispersion_lineaire(predictions, dossier / "04_nuage_mesure_estime.png")
    figures.comparaison_modeles(bilan, dossier / "06_comparaison_lineaire_mlp.png")
    print(f"\nMLP retenu : 14-{mlp.cachees}-1 ({mlp.n_parametres} paramètres), graine {cfg.GRAINE_MLP}")
    print(bilan.round(5).to_string())
    print(f"\nRésultats enregistrés dans {dossier}")


def etape6():
    print("=== ÉTAPE 6 — Évaluation finale sur Test ===")
    donnees = charger_donnees()
    test = donnees.loc[donnees[cfg.PARTITION].eq("Test")]
    segments = pt.segments_continus(test)
    propres, _ = pt.nettoyer(test[[*cfg.ENTREES_PRINCIPALES, cfg.CIBLE]], segments)
    R, y = rg.aligner(
        rg.construire_regresseurs(propres.loc[:, cfg.ENTREES_PRINCIPALES],
                                  cfg.RETARDS_REFERENCE, segments), propres[cfg.CIBLE]
    )
    if R.shape != (2957, 14):
        raise ValueError(f"Dimensions Test inattendues : {R.shape}")
    with np.load(cfg.DOSSIER_ETAPE4 / "modele_lineaire.npz", allow_pickle=False) as archive:
        noms = list(archive["regresseurs"])
        lineaire = Lineaire()
        lineaire.coef = archive["coef"]
    sauvegarde = joblib.load(cfg.DOSSIER_ETAPE5 / "modele_mlp.joblib")
    mlp = sauvegarde["modele"]
    if noms != list(R.columns) or sauvegarde["regresseurs"] != noms:
        raise ValueError("L’ordre des régresseurs diffère de celui des modèles sauvegardés.")
    if (mlp.cachees, mlp.graine, mlp.meilleure_epoque) != (5, 42, 4):
        raise ValueError("Le MLP sauvegardé diffère du modèle validé.")

    sigma = float(y.std(ddof=0))
    segments = segments.loc[R.index]
    resultats = test.loc[R.index, [cfg.HORODATAGE, cfg.JOUR, cfg.PARTITION]].copy()
    resultats["Segment"] = segments
    resultats["Mesuré"] = y
    scores = {}
    acf = pd.DataFrame(index=pd.RangeIndex(31, name="Retard"))
    with threadpool_limits(limits=1, user_api="blas"):
        for nom, modele in (("Linéaire", lineaire), ("MLP", mlp)):
            estime = pd.Series(modele.predict(R), index=R.index)
            resultats[nom] = estime
            residu = y - estime
            resultats[f"Résidu {nom}"] = residu
            rappel, retrouves, total = va.rappel_niveaux_eleves(
                y, estime, segments, cfg.SEUIL_PICS_CO_PPM, cfg.TOLERANCE_PICS_ECHANTILLONS
            )
            m = va.metriques(y, estime)
            scores[nom] = {
                **m, "|Biais| / écart-type CO": abs(m["Biais (ppm)"]) / sigma if sigma > 0 else np.nan,
                "Rappel CO élevé": rappel, "Points élevés retrouvés": retrouves,
                "Points élevés mesurés": total, "Estimations négatives": int(estime.lt(0).sum()),
                "Estimations négatives (%)": 100 * estime.lt(0).mean(),
                "CO estimé min (ppm)": estime.min(), "CO estimé max (ppm)": estime.max(),
            }
            acf[nom] = [va.autocorrelation(residu, segments, d) for d in acf.index]
    bilan = pd.DataFrame.from_dict(scores, orient="index").rename_axis("Modèle")
    criteres = va.criteres_acceptation(scores["MLP"], scores["Linéaire"], sigma, cfg.CRITERES_CO)
    gain = criteres.loc[criteres["Critère"].eq("RMSE linéaire / RMSE MLP"), "Résultat"].item()
    bilan["Rapport RMSE linéaire / modèle"] = [1.0, gain]
    bilan["Réduction RMSE (%)"] = [0.0, 100 * (1 - 1 / gain)]
    bilan["Autocorrélation retard 1"] = acf.loc[1]
    colonnes = ["Mesuré", "Linéaire", "MLP"]
    transitions, fenetres = va.transitions_observees(resultats, cfg.HORODATAGE, colonnes)

    dossier = cfg.DOSSIER_ETAPE6
    dossier.mkdir(parents=True, exist_ok=True)
    for nom, table in (
        ("metriques", bilan), ("predictions_residus", resultats.rename_axis("Index source")),
        ("criteres", criteres), ("autocorrelation", acf), ("transitions_observees", transitions),
    ):
        table.to_csv(dossier / f"{nom}.csv", sep=";", encoding="utf-8-sig",
                     index=nom not in ("criteres", "transitions_observees"),
                     na_rep="Non calculable")
    figures.diagnostics_test(resultats, colonnes, acf, dossier)
    figures.quatre_plot_residus(resultats, "Résidu Linéaire", "Linéaire",
                                dossier / "02_residus_lineaire.png")
    figures.quatre_plot_residus(resultats, "Résidu MLP", "MLP", dossier / "03_residus_mlp.png")
    figures.transitions_test(fenetres, colonnes, dossier / "05_transitions_observees.png")
    verdict = "OK" if criteres["Verdict"].eq("OK").all() else "NON OK"
    print(f"Test : {len(y)} observations, {segments.nunique()} segments, écart-type CO {sigma:.5f} ppm.")
    print(bilan.round(5).to_string(na_rep="Non calculable"))
    print(criteres.round(5).to_string(index=False))
    print(f"Verdict pédagogique du MLP : {verdict}")
    print(f"Transitions observées : {len(transitions)}")
    print(transitions.head(8).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Résultats enregistrés dans {dossier}")


def etape7():
    print("=== ÉTAPE 7 — Supervision et rejeu ===", flush=True)
    donnees = charger_donnees()
    archive = joblib.load(cfg.DOSSIER_ETAPE5 / "modele_mlp.joblib")
    mlp = archive["modele"]
    if (mlp.cachees, mlp.graine, mlp.meilleure_epoque) != (5, 42, 4):
        raise ValueError("Le modèle de supervision diffère du MLP validé.")
    train = donnees.loc[donnees[cfg.PARTITION].eq("Train")]
    validation = donnees.loc[donnees[cfg.PARTITION].eq("Validation")]
    test = donnees.loc[donnees[cfg.PARTITION].eq("Test")]
    capteurs = list(cfg.ENTREES_PRINCIPALES)
    bornes = train[capteurs].agg(["min", "max"])
    minimum, maximum = train[cfg.CIBLE].min(), train[cfg.CIBLE].max()

    def signaux(bloc):
        segments = pt.segments_continus(bloc).to_numpy()
        brut = pt.marquer_invalides(bloc[capteurs])
        X = rg.construire_regresseurs(brut, cfg.RETARDS_REFERENCE,
                                     pd.Series(segments, index=bloc.index))
        if list(X.columns) != archive["regresseurs"]:
            raise ValueError("Ordre des entrées différent de celui du MLP sauvegardé.")
        finies = np.isfinite(X).all(axis=1)
        estime = np.full(len(bloc), np.nan)
        with threadpool_limits(limits=1, user_api="blas"):
            estime[finies] = mlp.predict(X.loc[finies])
        hors_entrees = (brut.lt(bornes.loc["min"]) | brut.gt(bornes.loc["max"])).any(axis=1)
        raisons = np.select(
            [~finies, ~np.isfinite(estime), hors_entrees, (estime < minimum) | (estime > maximum)],
            ["Entrée invalide", "Estimation invalide", "Entrée hors plage Train",
             "Estimation hors plage CO Train"], default="",
        )
        mesure = pt.marquer_invalides(bloc[[cfg.CIBLE]])[cfg.CIBLE].to_numpy()
        return mesure, estime, segments, raisons

    def rejouer(mesure, estime, segments, raisons, calibration):
        return sv.superviser(mesure, estime, segments, raisons, calibration, cfg.GEL_N_MIN,
                            cfg.GEL_VARIATION_MIN_PPM, cfg.SUPERVISION_Z_PIC)

    paliers = {}
    for nom, bloc in (("Train", train), ("Validation", validation)):
        valeur = bloc[cfg.CIBLE]
        segments = pt.segments_continus(bloc)
        debut = valeur.ne(valeur.shift()) | segments.ne(segments.shift()).fillna(True)
        longueurs = debut.astype("int64").cumsum().value_counts()
        paliers[nom] = {"max": int(longueurs.max()), "au_moins_15": int(longueurs.ge(15).sum())}
    mesure_v, estime_v, segments_v, raisons_v = signaux(validation)
    p = sv.calibrer(mesure_v - estime_v, segments_v, k=cfg.CUSUM_K,
                    marge=cfg.CUSUM_MARGE, z_max=cfg.CUSUM_Z_MAX, h_min=cfg.CUSUM_H_MIN)
    print("Calibration Validation :", p, flush=True)
    print("Paliers exacts :", paliers)
    nominal_val = rejouer(mesure_v, estime_v, segments_v, raisons_v, p)
    print("Alarmes de gel sur Validation :", nominal_val["Alarme"].eq("gel").sum())

    original, estime, segments, raisons = signaux(test)
    if len(original) != 2957 or not np.all(segments[:1000] == segments[0]):
        raise ValueError("Les 1 000 points du banc d’essai doivent appartenir au premier segment Test.")
    officiel = rejouer(original, estime, segments, raisons, p)
    dates = test[cfg.HORODATAGE].to_numpy()

    def tracer_table(table, mesure, reference, prediction, blocs, horodatages):
        return table.assign(**{
            cfg.HORODATAGE: horodatages, "Segment": blocs, "CO original": reference,
            "Analyseur": mesure, "Estimation brute": prediction,
        })

    tables = {"rejeu": tracer_table(officiel, original, original, estime, segments, dates)}
    debut, duree = 400, 400
    scenarios = ("maintenance", "biais", "dérive", "gel")
    ref, soft, blocs, diagnostic = (x[:1000] for x in (original, estime, segments, raisons))
    copies = {nom: sv.injecter_defaut(ref, nom, debut, duree, p["sigma"]) for nom in scenarios}
    bilans = []
    for facteur in (0.5, 1.0, 2.0):
        seuil = {**p, "h": p["h"] * facteur}
        rejeu = officiel if facteur == 1 else rejouer(original, estime, segments, raisons, seuil)
        for nom, perturbe in copies.items():
            sortie = rejouer(perturbe, soft, blocs, diagnostic, seuil)
            bilan = sv.bilan_scenario(ref, perturbe, sortie, debut, duree, rejeu["Alarme"])
            delai = bilan["Délai (échantillons)"]
            bilans.append({
                "Multiplicateur de h": facteur, "h": seuil["h"], "Scénario": nom, **bilan,
                "Délai (minutes approx.)": None if delai is None else delai * cfg.PAS_NOMINAL_S / 60,
                "Alarmes rejeu non perturbé": int(rejeu["Alarme"].ne("").sum()),
            })
            if facteur == 1:
                trace = tracer_table(sortie, perturbe, ref, soft, blocs, dates[:1000])
                tables[nom] = trace.assign(**{"Panne simulée": trace.index.isin(range(debut, debut + duree))})

    dossier = cfg.DOSSIER_ETAPE7
    dossier.mkdir(parents=True, exist_ok=True)
    compromis = pd.DataFrame(bilans)
    synthese = compromis.loc[compromis["Multiplicateur de h"].eq(1)]
    for nom, table in (("scenarios_simules", synthese), ("compromis_seuils", compromis), *tables.items()):
        table.to_csv(dossier / f"{nom}.csv", sep=";", encoding="utf-8-sig", index=False)
    bornes.to_csv(dossier / "domaine_entrees_train.csv", sep=";", encoding="utf-8-sig")
    (dossier / "calibration.json").write_text(json.dumps({
        **p, "paliers": paliers, "gel_n_min": cfg.GEL_N_MIN, "gel_variation_min_ppm": cfg.GEL_VARIATION_MIN_PPM,
        "z_pic": cfg.SUPERVISION_Z_PIC, "plage_CO_Train_ppm": [float(minimum), float(maximum)],
        "scenarios": {"longueur_rejeu": 1000, "debut_index_0": debut, "duree": duree,
                      "biais_ppm": 5 * p["sigma"], "derive_finale_ppm": 12 * p["sigma"]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    figures.traces_supervision(tables, p["h"], dossier)
    figures.compromis_supervision(compromis, dossier)
    print("\nRejeu non perturbé, alarmes ou événements :")
    print(officiel.loc[officiel["Alarme"].ne(""), ["Alarme", "Source"]].to_string())
    print(officiel["Source"].value_counts().to_string())
    print("\nMotifs d’indisponibilité du logiciel :", officiel["Motif logiciel indisponible"].value_counts().to_dict())
    print("\nScénarios simulés, seuil officiel :")
    print(synthese.round(4).to_string(index=False, na_rep="—"))
    print(f"\nRésultats enregistrés dans {dossier}")


def etape8():
    print("=== ÉTAPE 8 — Assemblage et robustesse ===", flush=True)
    donnees = charger_donnees()
    blocs = donnees.loc[donnees[cfg.PARTITION].isin(("Train", "Validation"))]
    segments = pt.segments_continus(blocs)
    mesures, _ = pt.nettoyer(blocs[[*cfg.ENTREES_PRINCIPALES, cfg.CIBLE]], segments)
    X, y = rg.aligner(
        rg.construire_regresseurs(mesures.loc[:, cfg.ENTREES_PRINCIPALES],
                                  cfg.RETARDS_REFERENCE, segments), mesures[cfg.CIBLE]
    )
    partitions = rg.decouper_chrono(X.index, blocs[cfg.PARTITION])
    train, validation = partitions["Train"], partitions["Validation"]
    if (len(train), len(validation)) != (13795, 2956):
        raise ValueError("Effectifs inattendus pour l’étude de robustesse.")
    lignes = []
    with threadpool_limits(limits=1, user_api="blas"):
        for graine in cfg.GRAINES_ROBUSTESSE:
            mlp = MLP(5, graine, cfg.EPOQUES_MLP, cfg.PATIENCE_MLP)
            mlp.fit(X.loc[train], y.loc[train], X.loc[validation], y.loc[validation])
            scores = va.metriques(y.loc[validation], mlp.predict(X.loc[validation]))
            lignes.append({"Graine": graine, **scores, "Meilleure époque": mlp.meilleure_epoque,
                           "Époques exécutées": len(mlp.historique)})
            print(f"Graine {graine} : RMSE Validation {scores['RMSE (ppm)']:.5f} ppm", flush=True)
    robuste = pd.DataFrame(lignes)
    rmse = robuste["RMSE (ppm)"]
    synthese = {
        "RMSE moyenne (ppm)": float(rmse.mean()), "RMSE minimale (ppm)": float(rmse.min()),
        "RMSE maximale (ppm)": float(rmse.max()), "Écart-type population (ppm)": float(rmse.std(ddof=0)),
    }
    historiques = pd.read_csv(cfg.DOSSIER_ETAPE5 / "metriques.csv", sep=";", index_col=[0, 1])
    officiel = historiques.loc[("MLP", "Validation"), "RMSE (ppm)"]
    dossier = cfg.DOSSIER_ETAPE8
    dossier.mkdir(parents=True, exist_ok=True)
    robuste.to_csv(dossier / "robustesse_validation.csv", sep=";", encoding="utf-8-sig", index=False)
    pd.DataFrame([synthese]).to_csv(dossier / "robustesse_synthese.csv", sep=";", index=False,
                                   encoding="utf-8-sig")
    figures.robustesse_mlp(robuste.set_index("Graine"), officiel, dossier / "robustesse_validation.png")
    verdict = ecrire_rapport(donnees, robuste, synthese)
    print(f"Synthèse : {synthese}\nVerdict pédagogique : {verdict}\nRapport : {dossier / 'rapport.md'}")


def executer_toutes_etapes():
    etapes_1_a_4()
    etape5()
    etape6()
    etape7()


def main():
    # Reproduire les étapes 1 à 7 dans un espace isolé lorsque les résultats
    # officiels sont fournis. Le rapport s'appuie sur les résultats validés.
    noms = [f"DOSSIER_ETAPE{i}" for i in range(1, 8)]
    officiels = {nom: getattr(cfg, nom) for nom in noms}
    presents = [dossier.exists() for dossier in officiels.values()]
    if not any(presents):
        executer_toutes_etapes()
    else:
        if not all(presents):
            raise ValueError("Résultats officiels incomplets. Fournir les sept dossiers ou partir d’une copie sans résultats.")
        with TemporaryDirectory(prefix="soft_sensor_co_") as temporaire:
            try:
                for i, nom in enumerate(noms, 1):
                    setattr(cfg, nom, Path(temporaire) / f"etape{i}")
                executer_toutes_etapes()
            finally:
                for nom, dossier in officiels.items():
                    setattr(cfg, nom, dossier)
    etape8()


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--jusqua", type=int, choices=[4, 5, 6, 7, 8], default=8)
    etape = analyseur.parse_args().jusqua
    if etape == 4:
        etapes_1_a_4()
    elif etape == 5:
        etape5()
    elif etape == 6:
        etape6()
    elif etape == 7:
        etape7()
    else:
        main()
