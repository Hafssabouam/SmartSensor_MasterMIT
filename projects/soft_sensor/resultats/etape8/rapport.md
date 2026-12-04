# Rapport final du capteur logiciel CO

## 1. Chargement et exploration

Le classeur unique fournit 19,708 observations, 23 colonnes et un pas médian de 59.990 s. La cible est le CO mesuré en ppm.

| Partition_chronologique | lignes | debut | fin | jours | part (%) |
| --- | --- | --- | --- | --- | --- |
| Train | 13795 | 2016-09-30 20:37:47.965000 | 2016-10-11 14:01:02.087000 | 10 | 69.997 |
| Validation | 2956 | 2016-10-11 14:02:02.014000 | 2016-10-14 20:01:29.088000 | 3 | 14.999 |
| Test | 2957 | 2016-10-14 20:02:28.913000 | 2016-10-17 06:52:00.981000 | 2 | 15.004 |

![01 evolution temporelle](../etape1/01_evolution_temporelle.png)

![02 histogrammes](../etape1/02_histogrammes.png)

![03 correlations](../etape1/03_correlations.png)

## 2. Nettoyage

Les détecteurs sont comparés sur Train. Les hausses conjointes des résistances en fin d’expérience et le débit nul ont été conservés. La réparation est réservée aux trous internes de 1 à 3 points.

| Variable | 3 sigma | Hampel global | Hampel glissant | Supprimées | Réparées | NaN restants |
| --- | --- | --- | --- | --- | --- | --- |
| CO (ppm) | 0 | 0 | 0 | 0 | 0 | 0 |
| R1 (MOhm) | 349 | 1031 | 3 | 0 | 0 | 0 |
| R2 (MOhm) | 387 | 1029 | 3 | 0 | 0 | 0 |
| R3 (MOhm) | 297 | 927 | 3 | 0 | 0 | 0 |
| R4 (MOhm) | 121 | 322 | 0 | 0 | 0 | 0 |
| R5 (MOhm) | 132 | 363 | 1 | 0 | 0 | 0 |
| R6 (MOhm) | 188 | 665 | 2 | 0 | 0 | 0 |
| R7 (MOhm) | 142 | 429 | 1 | 0 | 0 | 0 |
| R8 (MOhm) | 13 | 6 | 0 | 0 | 0 | 0 |
| R9 (MOhm) | 25 | 19 | 0 | 0 | 0 | 0 |
| R10 (MOhm) | 5 | 1 | 0 | 0 | 0 | 0 |
| R11 (MOhm) | 9 | 3 | 0 | 0 | 0 | 0 |
| R12 (MOhm) | 11 | 1 | 0 | 0 | 0 | 0 |
| R13 (MOhm) | 16 | 3 | 0 | 0 | 0 | 0 |
| R14 (MOhm) | 1 | 0 | 0 | 0 | 0 | 0 |
| Flow rate (mL/min) | 9 | 650 | 431 | 0 | 0 | 0 |

![01 comparaison detecteurs](../etape2/01_comparaison_detecteurs.png)

![02 contexte alertes](../etape2/02_contexte_alertes.png)

![03 debit nul](../etape2/03_debit_nul.png)

![04 avant apres](../etape2/04_avant_apres.png)

## 3. Régresseurs et découpage

Les 14 résistances contemporaines sont retenues. R8 à R14 présentent leur association la plus forte avec le CO au retard zéro sur Train. L’alignement statique conserve les 19 708 lignes. Les pertes à retard positif sont comptées par segment.

| Retard (échantillons) | Train | Validation | Test |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0 |
| 1 | 10 | 3 | 2 |
| 15 | 150 | 45 | 30 |

![01 correlations croisees](../etape3/01_correlations_croisees.png)

![02 classement regresseurs](../etape3/02_classement_regresseurs.png)

## 4. Référence linéaire

Les moindres carrés sur Train donnent 15 paramètres, constante comprise. La forte colinéarité des entrées limite l’interprétation individuelle des coefficients.

| Partition | R | R2 | RMSE (ppm) | MAE (ppm) | Biais (ppm) |
| --- | --- | --- | --- | --- | --- |
| Train | 0.94609 | 0.89508 | 2.081 | 1.502 | -1.1702e-15 |
| Validation | 0.92043 | 0.83561 | 2.6093 | 1.8327 | -0.47648 |

| Terme | Coefficient |
| --- | --- |
| Constante | 23.389 |
| R1 (MOhm)(k-0) | 0.88321 |
| R2 (MOhm)(k-0) | -1.1247 |
| R3 (MOhm)(k-0) | 0.48346 |
| R4 (MOhm)(k-0) | 0.33699 |
| R5 (MOhm)(k-0) | -0.60862 |
| R6 (MOhm)(k-0) | 0.2799 |
| R7 (MOhm)(k-0) | 0.088938 |
| R8 (MOhm)(k-0) | 0.25303 |
| R9 (MOhm)(k-0) | 0.78313 |
| R10 (MOhm)(k-0) | 0.40818 |
| R11 (MOhm)(k-0) | -0.084464 |
| R12 (MOhm)(k-0) | -1.1163 |
| R13 (MOhm)(k-0) | -0.89221 |
| R14 (MOhm)(k-0) | -0.025671 |

![01 co mesure estime](../etape4/01_co_mesure_estime.png)

![02 nuage mesure estime](../etape4/02_nuage_mesure_estime.png)

![03 residus](../etape4/03_residus.png)

![04 coefficients](../etape4/04_coefficients.png)

## 5. MLP avec arrêt anticipé

Le MLP officiel 14–5–1 utilise la graine 42 et les poids de l’époque 4. Le choix repose sur la RMSE de Validation.

| Neurones | Paramètres | Meilleure époque | RMSE (ppm) |
| --- | --- | --- | --- |
| 5 | 81 | 4 | 2.2336 |
| 10 | 161 | 5 | 2.4086 |
| 15 | 241 | 3 | 2.4026 |
| 20 | 321 | 2 | 2.321 |
| 30 | 481 | 2 | 2.3757 |

| Modèle | Partition | R | R2 | RMSE (ppm) | MAE (ppm) | Biais (ppm) | Réduction RMSE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linéaire | Train | 0.94609 | 0.89508 | 2.081 | 1.502 | -1.1702e-15 | — |
| Linéaire | Validation | 0.92043 | 0.83561 | 2.6093 | 1.8327 | -0.47648 | — |
| MLP | Train | 0.95809 | 0.91764 | 1.8437 | 1.1511 | -0.059726 | 11.402 |
| MLP | Validation | 0.94152 | 0.87954 | 2.2336 | 1.5216 | -0.052646 | 14.399 |

![01 courbes apprentissage](../etape5/01_courbes_apprentissage.png)

![02 architectures](../etape5/02_architectures.png)

![03 co mesure estime](../etape5/03_co_mesure_estime.png)

![04 nuage mesure estime](../etape5/04_nuage_mesure_estime.png)

![05 residus](../etape5/05_residus.png)

![06 comparaison lineaire mlp](../etape5/06_comparaison_lineaire_mlp.png)

## 6. Validation finale

**Verdict pédagogique du MLP : OK.** Le résidu vaut CO mesuré moins CO estimé.

| Modèle | R | R2 | RMSE (ppm) | MAE (ppm) | Biais (ppm) | Autocorrélation retard 1 | Estimations négatives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linéaire | 0.95169 | 0.89273 | 2.082 | 1.5563 | 0.72347 | 0.30188 | 244 |
| MLP | 0.96015 | 0.90351 | 1.9745 | 1.3893 | 0.76353 | 0.36122 | 79 |

| Critère | Résultat | Opérateur | Seuil | Verdict |
| --- | --- | --- | --- | --- |
| R | 0.96015 | >= | 0.9 | OK |
| RMSE (ppm) | 1.9745 | <= | 3 | OK |
| RMSE linéaire / RMSE MLP | 1.0544 | >= | 1.05 | OK |
| \|Biais\| / écart-type CO | 0.12012 | <= | 0.2 | OK |

Sur Test, le rappel au niveau CO ≥ 20 ppm est de 5.04% (13/258) pour le MLP.

Les 175 transitions observées entre paliers sont des observations d’historique.

![01 comparaison test](../etape6/01_comparaison_test.png)

![02 residus lineaire](../etape6/02_residus_lineaire.png)

![03 residus mlp](../etape6/03_residus_mlp.png)

![04 autocorrelation](../etape6/04_autocorrelation.png)

![05 transitions observees](../etape6/05_transitions_observees.png)

## 7. Supervision

Le CUSUM utilise uniquement Validation pour la calibration. μ = 0.03549 ppm, σ = 1.61805 ppm et h = 98.62946. Le rejeu sans perturbation donne 0 alarme(s) et 4 publication(s) logicielle(s).

Les quatre perturbations sont des scénarios simulés. La supervision a été évaluée dans un cadre pédagogique.

| Scénario | Détectée | Délai (échantillons) | RMSE publiée (ppm) | RMSE analyseur perturbé (ppm) | Disponibilité (%) |
| --- | --- | --- | --- | --- | --- |
| maintenance | True | 0 | 2.3333 | — | 96.75 |
| biais | True | 100 | 4.5293 | 8.0903 | 99.5 |
| dérive | True | 112 | 2.6431 | 11.217 | 99.5 |
| gel | True | 19 | 2.6119 | 10.88 | 96.75 |

| Multiplicateur de h | Scénario | Délai (échantillons) | Alarmes rejeu non perturbé |
| --- | --- | --- | --- |
| 0.5 | maintenance | 0 | 0 |
| 0.5 | biais | 24 | 0 |
| 0.5 | dérive | 88 | 0 |
| 0.5 | gel | 19 | 0 |
| 1 | maintenance | 0 | 0 |
| 1 | biais | 100 | 0 |
| 1 | dérive | 112 | 0 |
| 1 | gel | 19 | 0 |
| 2 | maintenance | 0 | 0 |
| 2 | biais | 151 | 0 |
| 2 | dérive | 163 | 0 |
| 2 | gel | 19 | 0 |

![biais](../etape7/biais.png)

![compromis seuils](../etape7/compromis_seuils.png)

![dérive](../etape7/d%C3%A9rive.png)

![gel](../etape7/gel.png)

![maintenance](../etape7/maintenance.png)

![rejeu](../etape7/rejeu.png)

## 8. Assemblage et robustesse

Les cinq essais utilisent l’architecture et les hyperparamètres officiels. Les scores sont calculés sur Validation. Le modèle officiel reste celui de graine 42.

| Graine | R | R2 | RMSE (ppm) | MAE (ppm) | Biais (ppm) | Meilleure époque | Époques exécutées |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.945 | 0.87761 | 2.2514 | 1.6057 | 0.78127 | 400 | 400 |
| 2 | 0.93302 | 0.86479 | 2.3664 | 1.6062 | -0.43978 | 6 | 46 |
| 3 | 0.94307 | 0.87515 | 2.274 | 1.5576 | 0.48983 | 400 | 400 |
| 4 | 0.94157 | 0.88026 | 2.2269 | 1.4868 | 0.36314 | 83 | 123 |
| 5 | 0.94259 | 0.87098 | 2.3116 | 1.6028 | 0.22076 | 4 | 44 |

| RMSE moyenne (ppm) | RMSE minimale (ppm) | RMSE maximale (ppm) | Écart-type population (ppm) |
| --- | --- | --- | --- |
| 2.286 | 2.2269 | 2.3664 | 0.048913 |

Les variations entre graines décrivent la sensibilité à l’initialisation sur un seul découpage temporel. Le faible rappel à 20 ppm limite l’usage pour la détection des niveaux élevés.

![robustesse validation](robustesse_validation.png)
