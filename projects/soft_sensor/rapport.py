"""Assemblage du bilan et du rapport à partir des résultats du projet."""

import json
import os
from urllib.parse import quote

import pandas as pd

import config as cfg
from chargement import audit_temps, resume_partitions

NB_FIGURES = (3, 4, 2, 4, 6, 5, 6, 1)


def ecrire_rapport(donnees, robustesse, synthese):
    dossiers = [getattr(cfg, f"DOSSIER_ETAPE{i}") for i in range(1, 9)]
    d1, d2, d3, d4, d5, d6, d7, d8 = dossiers

    def lire(dossier, nom):
        return pd.read_csv(dossier / f"{nom}.csv", sep=";", na_values=["Non calculable"])

    def valeurs(table):
        return json.loads(table.to_json(orient="records", force_ascii=False, date_format="iso",
                                        double_precision=15))

    def tableau(table):
        def cellule(v):
            if pd.isna(v):
                return "—"
            if isinstance(v, float):
                return f"{v:.5g}"
            return str(v).replace("|", r"\|")

        lignes = [table.columns, ["---"] * len(table.columns), *table.itertuples(index=False, name=None)]
        return "\n".join("| " + " | ".join(map(cellule, ligne)) + " |" for ligne in lignes)

    partitions = resume_partitions(donnees).reset_index()
    nettoyage = lire(d2, "bilan_train")
    pertes = lire(d3, "pertes_par_retard")
    lineaire = lire(d4, "metriques")
    coefficients = lire(d4, "coefficients")
    modeles = lire(d5, "metriques")
    architectures = lire(d5, "architectures_validation")
    scores = lire(d6, "metriques")
    criteres = lire(d6, "criteres")
    acf = lire(d6, "autocorrelation")
    transitions = lire(d6, "transitions_observees")
    rejeu = lire(d7, "rejeu")
    scenarios = lire(d7, "scenarios_simules")
    compromis = lire(d7, "compromis_seuils")
    calibration = json.loads((d7 / "calibration.json").read_text(encoding="utf-8"))
    hyper = json.loads((d5 / "hyperparametres.json").read_text(encoding="utf-8"))
    sources = rejeu["Source"].value_counts().to_dict()
    alarmes = int(rejeu["Alarme"].notna().sum())
    retenu = scores.loc[scores["Modèle"].eq("MLP")].iloc[0]
    verdict = "OK" if criteres["Verdict"].eq("OK").all() else "NON OK"
    repere_temps = audit_temps(donnees)
    limite = (
        f"Sur Test, le rappel au niveau CO ≥ 20 ppm est de "
        f"{retenu['Rappel CO élevé']:.2%} ({int(retenu['Points élevés retrouvés'])}/"
        f"{int(retenu['Points élevés mesurés'])}) pour le MLP."
    )
    bilan = {
        "dataset": {"fichier": cfg.CLASSEUR.name, "feuille": cfg.FEUILLE_DONNEES,
                    "lignes": len(donnees), "colonnes": list(donnees.columns),
                    "cible": cfg.CIBLE, "unite_cible": "ppm", "pas_nominal_s": cfg.PAS_NOMINAL_S,
                    "pas_median_s": float(repere_temps["ecarts_internes"].median()),
                    "ruptures_internes": len(repere_temps["ruptures_internes"])},
        "partitions": valeurs(partitions),
        "nettoyage": {"bilan_train": valeurs(nettoyage), "politique": "Invalidités objectives seulement"},
        "regresseurs": {"retards": cfg.RETARDS_REFERENCE, "pertes_structurelles": valeurs(pertes)},
        "lineaire": {"train_validation": valeurs(lineaire), "coefficients": valeurs(coefficients)},
        "mlp": {"hyperparametres": hyper, "comparatif_train_validation": valeurs(modeles),
                "architectures_validation": valeurs(architectures)},
        "test": {"performances": valeurs(scores), "criteres": valeurs(criteres),
                 "autocorrelation_residus": valeurs(acf), "transitions_observees": len(transitions),
                 "convention_residu": "mesuré moins estimé"},
        "supervision": {"calibration": calibration, "alarmes_rejeu": alarmes, "sources": sources,
                        "scenarios_simules": valeurs(scenarios), "compromis": valeurs(compromis)},
        "robustesse_validation": {"essais": valeurs(robustesse), "statistiques": synthese},
        "verdict_pedagogique": verdict,
        "limites": [limite, "Les estimations négatives sont conservées dans les métriques.",
                    "Les résidus sont autocorrélés.", "La supervision a été évaluée en rejeu."],
    }
    (d8 / "metriques.json").write_text(
        json.dumps(bilan, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    metriques = ["Modèle", "R", "R2", "RMSE (ppm)", "MAE (ppm)", "Biais (ppm)"]
    sections = [
        ("Chargement et exploration", [
            f"Le classeur unique fournit {len(donnees):,} observations, {len(donnees.columns)} colonnes "
            f"et un pas médian de {bilan['dataset']['pas_median_s']:.3f} s. La cible est le CO mesuré en ppm.",
            tableau(partitions),
        ]),
        ("Nettoyage", [
            "Les détecteurs sont comparés sur Train. Les hausses conjointes des résistances en fin "
            "d’expérience et le débit nul ont été conservés. La réparation est réservée aux trous internes de 1 à 3 points.",
            tableau(nettoyage),
        ]),
        ("Régresseurs et découpage", [
            "Les 14 résistances contemporaines sont retenues. R8 à R14 présentent leur association "
            "la plus forte avec le CO au retard zéro sur Train. L’alignement statique conserve les "
            "19 708 lignes. Les pertes à retard positif sont comptées par segment.",
            tableau(pertes.iloc[[0, 1, -1]]),
        ]),
        ("Référence linéaire", [
            "Les moindres carrés sur Train donnent 15 paramètres, constante comprise. La forte "
            "colinéarité des entrées limite l’interprétation individuelle des coefficients.",
            tableau(lineaire[["Partition", *metriques[1:]]]), tableau(coefficients),
        ]),
        ("MLP avec arrêt anticipé", [
            f"Le MLP officiel 14–5–1 utilise la graine {hyper['random_state']} et les poids de "
            f"l’époque {hyper['meilleure_epoque']}. Le choix repose sur la RMSE de Validation.",
            tableau(architectures[["Neurones", "Paramètres", "Meilleure époque", "RMSE (ppm)"]]),
            tableau(modeles[[*metriques[:1], "Partition", *metriques[1:], "Réduction RMSE (%)"]]),
        ]),
        ("Validation finale", [
            f"**Verdict pédagogique du MLP : {verdict}.** Le résidu vaut CO mesuré moins CO estimé.",
            tableau(scores[[*metriques, "Autocorrélation retard 1", "Estimations négatives"]]),
            tableau(criteres), limite,
            f"Les {len(transitions)} transitions observées entre paliers sont des observations d’historique.",
        ]),
        ("Supervision", [
            f"Le CUSUM utilise uniquement Validation pour la calibration. μ = {calibration['mu']:.5f} ppm, "
            f"σ = {calibration['sigma']:.5f} ppm et h = {calibration['h']:.5f}. "
            f"Le rejeu sans perturbation donne {alarmes} alarme(s) et "
            f"{sources.get('logiciel', 0)} publication(s) logicielle(s).",
            "Les quatre perturbations sont des scénarios simulés. La supervision a été évaluée dans un cadre pédagogique.",
            tableau(scenarios[["Scénario", "Détectée", "Délai (échantillons)", "RMSE publiée (ppm)",
                                "RMSE analyseur perturbé (ppm)", "Disponibilité (%)"]]),
            tableau(compromis[["Multiplicateur de h", "Scénario", "Délai (échantillons)",
                                 "Alarmes rejeu non perturbé"]]),
        ]),
        ("Assemblage et robustesse", [
            "Les cinq essais utilisent l’architecture et les hyperparamètres officiels. Les scores "
            "sont calculés sur Validation. Le modèle officiel reste celui de graine 42.",
            tableau(robustesse), tableau(pd.DataFrame([synthese])),
            "Les variations entre graines décrivent la sensibilité à l’initialisation sur un seul "
            "découpage temporel. Le faible rappel à 20 ppm limite l’usage pour la détection des niveaux élevés.",
        ]),
    ]
    lignes = ["# Rapport final du capteur logiciel CO"]
    for i, ((titre, contenu), dossier, attendu) in enumerate(zip(sections, dossiers, NB_FIGURES, strict=True), 1):
        graphiques = sorted(dossier.glob("*.png"))
        if len(graphiques) != attendu:
            raise ValueError(f"Étape {i} : {len(graphiques)} graphiques, {attendu} attendus.")
        lignes.extend([f"## {i}. {titre}", *contenu])
        for image in graphiques:
            relatif = os.path.relpath(image, d8).replace(os.sep, "/")
            lignes.append(f"![{image.stem.replace('_', ' ')}]({quote(relatif, safe='/')})")
    (d8 / "rapport.md").write_text("\n\n".join(lignes) + "\n", encoding="utf-8")
    return verdict
