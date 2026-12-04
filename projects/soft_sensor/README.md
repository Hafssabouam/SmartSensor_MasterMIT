# Capteur logiciel de concentration en CO

Ce projet pédagogique de capteur logiciel estime la concentration de monoxyde de carbone à partir de quatorze résistances. Il compare une régression linéaire à un réseau MLP, puis évalue un superviseur CUSUM qui peut publier la mesure de l’analyseur ou une estimation de secours.

## Données et objectifs

Le projet utilise exclusivement `Hiba_Temperature_Modulation_Simplifie.xlsx`. La feuille `Donnees_Soft_Sensor` contient 19 708 observations moyennées par minute et 23 colonnes. `Guide` et `Notes` décrivent la source et les conventions du classeur. La cible est `CO (ppm)`. Les entrées sont `R1 (MOhm)` à `R14 (MOhm)`, au retard zéro.

| Partition fournie | Observations | Usage |
|---|---:|---|
| Train | 13 795 | Ajuster les modèles et les normalisations, explorer les entrées et les retards |
| Validation | 2 956 | Arrêt anticipé, choix de l’architecture, robustesse et calibration CUSUM |
| Test | 2 957 | Verdict final et rejeu de supervision |

La méthodologie suit le tutoriel fourni. Le chargement Excel remplace le simulateur. Les fenêtres glissantes, les retards et le CUSUM sont bornés par segment continu. Les quatre perturbations injectées à l’étape 7 servent exclusivement au rejeu du superviseur.

## Architecture

| Fichier | Rôle |
|---|---|
| `config.py` | Chemins relatifs au projet, colonnes, critères et paramètres |
| `chargement.py` | Lecture du classeur et audit d’intégrité |
| `pretraitement.py` | Détecteurs, invalidités objectives et interpolation locale |
| `regresseurs.py` | Retards, alignement et découpage d’origine |
| `modeles.py` | Moindres carrés et MLP avec normalisation et arrêt anticipé |
| `validation.py` | Métriques, critères, rappel, résidus et transitions |
| `supervision.py` | Calibration, CUSUM, gel et logique de publication |
| `figures.py` | Génération des graphiques |
| `rapport.py` | Agrégation JSON et génération du rapport Markdown |
| `main.py` | Exécution de la chaîne complète |
| `verifier.py` | Points de contrôle des huit étapes et vérification des liens |
| `resultats/etape1/` à `resultats/etape8/` | Livrables, modèles officiels et rapport |

## Installation et exécution

L’environnement de référence est **Python 3.15.1**. Exécuter les commandes depuis le dossier contenant `main.py`. Le fichier `requirements.txt` verrouille les versions exactes.

PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe verifier.py 8
.\.venv\Scripts\python.exe -m pip check
```

Linux ou macOS

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
.venv/bin/python verifier.py 8
.venv/bin/python -m pip check
```

Avec les résultats officiels fournis, `main.py` reproduit les étapes 1 à 7 dans un dossier temporaire et construit le rapport à partir des livrables validés. Dans une copie du projet sans les dossiers `resultats/etape1` à `resultats/etape7`, la même commande construit les livrables depuis le classeur. L’étude de robustesse exécute les graines 1 à 5 sur le seul découpage Train/Validation. La graine officielle reste 42, avec les poids de l’époque 4. Les résultats numériques peuvent varier légèrement selon Python, le système et la bibliothèque BLAS.

## Résultats et limites

| Indicateur | Régression linéaire | MLP 14–5–1 |
|---|---:|---:|
| RMSE Validation | 2,609 ppm | 2,234 ppm |
| RMSE Test | 2,082 ppm | 1,975 ppm |
| R² Test | 0,8927 | 0,9035 |
| Rappel à CO ≥ 20 ppm sur Test | 0/258 | 13/258 (5,04 %) |

Les quatre critères pédagogiques du MLP passent sur Test. Le gain de RMSE est de 5,16 %. **Le rappel faible à 20 ppm constitue une limite majeure pour la détection des niveaux élevés.** Les estimations négatives sont conservées dans l’évaluation et écartées de la publication de secours selon les bornes de Train.

Le seuil CUSUM officiel de 98,63 est calibré sur Validation. Le rejeu non perturbé comporte quatre basculements ponctuels et aucune alarme persistante. Les quatre pannes simulées sont détectées au seuil officiel. Les essais sont des rejeux pédagogiques sur un seul historique, avec une disponibilité du secours qui dépend de la validité des entrées et de l’estimation.

- [Rapport complet](resultats/etape8/rapport.md)
- [Bilan consolidé](resultats/etape8/metriques.json)
- [Étude de robustesse](resultats/etape8/robustesse_validation.csv)

## Arborescence exhaustive de l'archive

```text
Projet_Soft_Sensor_CO/
|-- chargement.py
|-- config.py
|-- figures.py
|-- Hiba_Temperature_Modulation_Simplifie.xlsx
|-- main.py
|-- modeles.py
|-- pretraitement.py
|-- rapport.py
|-- README.md
|-- regresseurs.py
|-- requirements.txt
|-- supervision.py
|-- Tutoriel_Projet_Soft_Sensor_A_a_Z.pdf
|-- validation.py
|-- verifier.py
`-- resultats/
    |-- etape1/
    |   |-- 01_evolution_temporelle.png
    |   |-- 02_histogrammes.png
    |   `-- 03_correlations.png
    |-- etape2/
    |   |-- 01_comparaison_detecteurs.png
    |   |-- 02_contexte_alertes.png
    |   |-- 03_debit_nul.png
    |   |-- 04_avant_apres.png
    |   `-- bilan_train.csv
    |-- etape3/
    |   |-- 01_correlations_croisees.png
    |   |-- 02_classement_regresseurs.png
    |   |-- correlations_croisees_train.csv
    |   `-- pertes_par_retard.csv
    |-- etape4/
    |   |-- 01_co_mesure_estime.png
    |   |-- 02_nuage_mesure_estime.png
    |   |-- 03_residus.png
    |   |-- 04_coefficients.png
    |   |-- coefficients.csv
    |   |-- metriques.csv
    |   `-- modele_lineaire.npz
    |-- etape5/
    |   |-- 01_courbes_apprentissage.png
    |   |-- 02_architectures.png
    |   |-- 03_co_mesure_estime.png
    |   |-- 04_nuage_mesure_estime.png
    |   |-- 05_residus.png
    |   |-- 06_comparaison_lineaire_mlp.png
    |   |-- architectures_validation.csv
    |   |-- courbes_apprentissage.csv
    |   |-- hyperparametres.json
    |   |-- metriques.csv
    |   `-- modele_mlp.joblib
    |-- etape6/
    |   |-- 01_comparaison_test.png
    |   |-- 02_residus_lineaire.png
    |   |-- 03_residus_mlp.png
    |   |-- 04_autocorrelation.png
    |   |-- 05_transitions_observees.png
    |   |-- autocorrelation.csv
    |   |-- criteres.csv
    |   |-- metriques.csv
    |   |-- predictions_residus.csv
    |   `-- transitions_observees.csv
    |-- etape7/
    |   |-- biais.csv
    |   |-- biais.png
    |   |-- calibration.json
    |   |-- compromis_seuils.csv
    |   |-- compromis_seuils.png
    |   |-- domaine_entrees_train.csv
    |   |-- dérive.csv
    |   |-- dérive.png
    |   |-- gel.csv
    |   |-- gel.png
    |   |-- limite_niveaux_eleves.txt
    |   |-- maintenance.csv
    |   |-- maintenance.png
    |   |-- rejeu.csv
    |   |-- rejeu.png
    |   `-- scenarios_simules.csv
    `-- etape8/
        |-- metriques.json
        |-- rapport.md
        |-- robustesse_synthese.csv
        |-- robustesse_validation.csv
        `-- robustesse_validation.png
```

## Interface CO Smart Sensor

Lancer l’interface locale avec l’environnement du projet activé.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sous Windows, la commande équivalente sans activation est `.\.venv\Scripts\python.exe -m streamlit run app.py`. Ouvrir l’adresse locale annoncée par Streamlit, généralement `http://127.0.0.1:8501`.

L’application propose six pages. Le tableau de bord, la comparaison des modèles, le rejeu CUSUM et le rapport lisent les livrables validés dans `resultats/`. La prédiction charge les deux modèles officiels et affiche leurs sorties brutes. Les entrées hors des plages de Train et les estimations négatives sont signalées.

Pour tester la prédiction par lot, télécharger les cinq lignes de Train depuis la page Prédiction, importer le fichier Excel, puis cliquer sur **Prédire le lot**. Le CSV exporté contient les deux prédictions et les diagnostics par ligne. La feuille officielle est lue lorsqu’elle existe dans le classeur importé. La première feuille est utilisée dans les autres cas. Les unités sont vérifiées par les libellés d’en-tête.

Le code de l’interface est dans `app.py` et `interface/donnees.py`. Le thème local se trouve dans `.streamlit/config.toml`. Le rejeu utilise les traces persistées de l’étape 7 et différencie le Test original des quatre simulations. La supervision reste un exercice pédagogique. Le rappel du MLP au niveau de 20 ppm est de 5,04 % sur Test.
