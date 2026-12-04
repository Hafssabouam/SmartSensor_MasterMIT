# SmartSensor – Intelligent Soft Sensing Platform

Projet de Master, **ENSAM Casablanca**. SmartSensor rassemble quatre travaux de capteurs logiciels dans une interface locale de démonstration. Un capteur logiciel utilise des mesures accessibles pour estimer une grandeur mesurée par un analyseur de référence.

## Installation et lancement

Utiliser **Python 3.12**. Depuis PowerShell à la racine de SmartSensor :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Ouvrir [SmartSensor](http://127.0.0.1:8000) ou la [documentation API](http://127.0.0.1:8000/docs). Avec l’environnement activé, la commande est `python app.py`. Plotly.js est fourni par le paquet Plotly et servi localement. La démonstration fonctionne sans CDN après installation.

## Architecture

```text
SmartSensor/
├── app.py                      # FastAPI, pages et API JSON
├── services/
│   ├── catalog.py              # Lecture, profils et métriques archivées
│   ├── inference.py            # Modèles fournis et régresseurs
│   └── replay.py               # Rejeu, CUSUM et scénarios
├── projects/
│   ├── soft_sensor/            # Classeur, scripts, modèles et huit étapes
│   ├── methane/                # Fichier ARFF/TXT, modèles et huit étapes
│   ├── air_quality/            # CSV UCI, révision et campagnes historiques
│   └── master_mit/             # Datasets, scripts, prédictions et résultats
├── templates/                  # Pages Jinja2/HTML5
├── static/                     # CSS et JavaScript
├── tests/test_platform.py
├── requirements.txt
├── .gitignore
└── README.md
```

L’interface utilise HTML5, CSS3, JavaScript, FastAPI, Jinja2 et Plotly.js. NumPy, pandas, openpyxl, scikit-learn et joblib lisent les données ou assurent l’inférence. Matplotlib, SciPy, statsmodels et seaborn couvrent également les vérifications et scripts scientifiques fournis. Les anciennes interfaces sont conservées comme sources de référence dans les sous-projets. Les imports homonymes des anciens scripts sont isolés lorsqu’ils sont appelés depuis la racine. Les modèles sérialisés fournis sont chargés par un chemin local fixe.

## Projets et résultats archivés

| Projet | Observations | Méthodes et disponibilité |
| --- | ---: | --- |
| CO par modulation thermique | 19 708 | 14 résistances, régression affine et MLP. Diagnostic 3σ/Hampel, profil avant/après, partitions chronologiques, robustesse et CUSUM archivés. |
| Méthane | 13 368 | Sept variables, cible à six lignes d’horizon selon le protocole archivé, purge entre partitions, linéaire, MLP et persistance comme référence. CUSUM et scénarios archivés. |
| Qualité de l’air | 9 357 | Huit entrées, quatre gaz, linéaire, MLP et candidat retenu par gaz. Les candidats dynamiques utilisent jusqu’à 24 heures de retard. Une révision et trois campagnes historiques sont documentées. |
| Master MIT | 58 | Dataset actif `undermodilation.csv`, 16 maxima, cibles acétone et éthanol. Régression linéaire, forêt aléatoire, MLP, validation par sessions, prédictions hors pli et CUSUM archivés. Deux autres datasets sont conservés dans la bibliothèque. |

- **CO**, test chronologique. RMSE de 2,082 ppm pour le linéaire et 1,975 ppm pour le MLP. Le MLP retrouve 13 des 258 points de CO élevé selon le critère archivé. Voir `projects/soft_sensor/resultats/etape6/metriques.csv`.
- **Méthane**, test chronologique. RMSE de 0,07119 % CH₄ pour le linéaire, de 0,08168 % CH₄ pour le MLP et de 0,07881 % CH₄ pour la persistance. Voir `projects/methane/resultats/etape6/metriques.csv`.
- **Qualité de l’air**, révision 2024101. Seul le benzène satisfait l’ensemble des critères archivés. Son RMSE est de 0,2087 µg/m³. Le rapport requiert une campagne indépendante pour la validation prospective. Voir `projects/air_quality/resultats/qualite_air_graine_2024101/rapport.md`.
- **Master MIT**, résultats globaux archivés. R² de 0,9581 pour la forêt aléatoire sur `ace_conc` et de 0,8957 pour le linéaire sur `eth_conc`. Les métriques du bloc de contrôle figurent dans un fichier distinct. Voir `projects/master_mit/resultats/performances_globales.csv` et `metriques_controle.csv`.

Les tableaux de comparaison sont regroupés par grandeur. Les codes sentinelles sont comptabilisés séparément et exclus des profils numériques des variables étudiées. Les courbes et tableaux originaux restent consultables dans les étapes scientifiques et dans les rapports.

## Prédiction et supervision

Les formulaires couvrent 16 options de prédiction sur trois projets. Choisir un modèle puis saisir les variables ou charger une ligne valide par son indice à partir de zéro. Pour la qualité de l’air, les exemples respectent la continuité horaire et le repli causal vers la mesure courante employé lors de la révision. Les régressions appliquent les scalers ou pipelines sérialisés lorsque le modèle en comporte. Les estimations produites dans l’onglet du navigateur peuvent être exportées en CSV.

Le rejeu affiche les estimations archivées, la référence, le résidu et, selon le projet, les alarmes ou l’état consigné. Les perturbations de bruit, biais, dérive, blocage et maintenance concernent l’analyseur de référence. Les scénarios existants CO et méthane sont repris lorsque disponibles. Le bruit est généré à la demande avec une graine fixe et la calibration archivée. Pour l’air, le CUSUM est recalculé sur le plus long segment horaire contigu. Ces écrans servent à la simulation historique.

Master MIT ne fournit ni modèle sérialisé ni unités de sortie confirmées. Il offre le rejeu de ses traces et les tableaux de pannes archivés. L’interface ne recalcule pas les métriques officielles à partir de scénarios. Le MLP CO a été sérialisé avec scikit-learn 1.9.1, alors que l’environnement commun utilise 1.8.0 pour les modèles air et méthane. L’avertissement de compatibilité est visible au chargement. Le test vérifie le résultat du modèle rechargé sur un échantillon d’archive.

## Vérification locale

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --check static/js/app.js
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
foreach ($project in 'soft_sensor', 'methane', 'air_quality', 'master_mit') {
    Push-Location "projects/$project"
    if ($project -eq 'soft_sensor') { & $python verifier.py 8 } else { & $python verifier.py }
    Pop-Location
}
```

Les tests d’intégration vérifient les pages des quatre projets, le chargement des données, l’affichage des fichiers, les estimations sur des lignes archivées pour les 16 options et les scénarios disponibles. Les scripts d’entraînement d’origine écrivent dans leurs dossiers de résultats. Pour relancer un entraînement, travailler dans une copie.

## Attribution et publication

- AirQualityUCI, Saverio Vito, UCI Machine Learning Repository, CC BY 4.0. [Notice Air Quality](https://doi.org/10.24432/C59K5F)
- Le format des mesures du projet CO correspond à la source UCI de Javier Burgus, CC BY 4.0. Le classeur et le CSV fournis sont des versions préparées pour le projet. Confirmer leur chaîne de transformation et leurs droits de redistribution. [Notice Gas sensor array temperature modulation](https://doi.org/10.24432/C5S302)
- Le dataset actif Master MIT correspond à la source UCI d’Andrey Ziyatdinov et Jordi Fonollosa, CC BY 4.0. Confirmer la provenance exacte de la copie renommée. [Notice Gas sensor array under flow modulation](https://doi.org/10.24432/C5BG7G)
- Le fichier méthane cite Marek Sikora, Łukasz Wróbel et Adam Gudyś. Les fichiers fournis ne documentent pas de licence de redistribution. Vérifier les droits de ce fichier et des tutoriels PDF avant tout envoi.
- Vérifier les mentions nominatives du classeur et du CSV CO ainsi que les identifiants de graine dans la configuration AirQuality. La recherche de secrets évidents dans les sources texte n’a rien signalé. Une inspection manuelle des documents demeure nécessaire avant diffusion.

Aucun fichier du paquet final ne dépasse 8 Mo. Aucun fichier n’exige Git LFS. Les ZIP sources, y compris le ZIP imbriqué dans le projet CO, restent dans le dossier de travail et sont exclus de Git et du paquet final. Les environnements et l’historique Git embarqué de Master MIT sont également exclus.

Après accord de redistribution et création d’un dépôt GitHub vide :

```powershell
git init -b main
git add .gitignore README.md app.py requirements.txt projects services static templates tests
git diff --cached --stat
git ls-files -- templates static
git commit -m "Intégrer la plateforme académique SmartSensor"
git remote add origin https://github.com/VOTRE_COMPTE/SmartSensor.git
git push -u origin main
```
