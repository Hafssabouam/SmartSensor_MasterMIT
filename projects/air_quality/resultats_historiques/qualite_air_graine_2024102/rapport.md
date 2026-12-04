# Rapport - Capteur logiciel qualité de l'air - graine 2024102

Données réelles AirQuality (UCI), 9357 heures. Blocs : 4061 / 1477 / 1846 lignes (apprentissage / validation / contrôle). Modèle retenu sur la validation : **MLP** (11 neurones cachés).

## Précision sur le bloc de contrôle

| Gaz | Modèle | R | RMSE | MAE | biais |
|---|---|---:|---:|---:|---:|
| CO (mg/m3) | Linéaire | 0.918 | 0.6857 | 0.563 | 0.423 |
| CO (mg/m3) | MLP | 0.912 | 0.5782 | 0.3828 | -0.154 |
| CO (mg/m3) | Moyenne de réseaux | 0.923 | 0.5288 | 0.3363 | -0.0343 |
| C6H6 (ug/m3) | Linéaire | 0.992 | 3.06 | 2.873 | 2.87 |
| C6H6 (ug/m3) | MLP | 0.996 | 0.6994 | 0.5782 | -0.192 |
| C6H6 (ug/m3) | Moyenne de réseaux | 0.999 | 0.4299 | 0.3281 | -0.263 |
| NOx (ppb) | Linéaire | 0.921 | 140 | 102.9 | 98 |
| NOx (ppb) | MLP | 0.934 | 83.2 | 57.25 | 31.6 |
| NOx (ppb) | Moyenne de réseaux | 0.942 | 93.07 | 63.39 | 52.5 |
| NO2 (ug/m3) | Linéaire | 0.805 | 58.48 | 50.17 | 49.7 |
| NO2 (ug/m3) | MLP | 0.845 | 58.02 | 49.25 | 48.2 |
| NO2 (ug/m3) | Moyenne de réseaux | 0.823 | 65.57 | 56.89 | 56.6 |

## Critères d'acceptation (fixés avant les résultats)

### CO

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9122 | >= 0.9 | OK |
| RMSE | 0.5782 | <= 0.5 | ÉCHEC |
| Gain RMSE vs linéaire | 1.186 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.1133 | <= 0.2 | OK |

### C6H6

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9956 | >= 0.9 | OK |
| RMSE | 0.6994 | <= 1.5 | OK |
| Gain RMSE vs linéaire | 4.375 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.02889 | <= 0.2 | OK |

### NOx

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.934 | >= 0.9 | OK |
| RMSE | 83.2 | <= 60.0 | ÉCHEC |
| Gain RMSE vs linéaire | 1.682 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.1519 | <= 0.2 | OK |

### NO2

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.8449 | >= 0.9 | ÉCHEC |
| RMSE | 58.02 | <= 25.0 | ÉCHEC |
| Gain RMSE vs linéaire | 1.008 | >= 1.05 | ÉCHEC |
| |biais| / écart-type de y | 0.9504 | <= 0.2 | ÉCHEC |


## Supervision (pannes simulées sur la mesure de l'analyseur)

| Gaz | Fausse alarme sans panne | Panne | Détectée | Délai (h) | RMSE publié | RMSE analyseur seul |
|---|---|---|---|---:|---:|---:|
| CO | non | maintenance | oui | 0 | 0.4357 | - |
| CO | non | biais | oui | 158 | 1.178 | 1.636 |
| CO | non | derive | oui | 245 | 1.225 | 2.271 |
| CO | non | gel | oui | 15 | 0.4432 | 1.555 |
| C6H6 | non | maintenance | oui | 0 | 0.7433 | - |
| C6H6 | non | biais | oui | 82 | 1.562 | 2.961 |
| C6H6 | non | derive | oui | 146 | 1.142 | 3.753 |
| C6H6 | non | gel | oui | 15 | 0.7602 | 6.99 |
| NOx | non | maintenance | oui | 0 | 77.85 | - |
| NOx | non | biais | oui | 64 | 167.8 | 334.2 |
| NOx | non | derive | oui | 143 | 124.2 | 464.3 |
| NOx | non | gel | oui | 15 | 79.12 | 250.1 |
| NO2 | OUI (éch. 748) | maintenance | oui | 0 | 70.12 | - |
| NO2 | OUI (éch. 748) | biais | oui | 73 | 89.13 | 126.9 |
| NO2 | OUI (éch. 748) | derive | oui | 120 | 69.36 | 176.3 |
| NO2 | OUI (éch. 748) | gel | oui | 15 | 68.91 | 65.29 |

## Verdict par gaz

- CO : **NON VALIDÉ**
- C6H6 : **VALIDÉ**
- NOx : **NON VALIDÉ**
- NO2 : **NON VALIDÉ**

**Verdict global : NON VALIDÉ**

![01_exploration](figures/01_exploration.png)
![02_detecteurs](figures/02_detecteurs.png)
![03_correlation_croisee](figures/03_correlation_croisee.png)
![03_correlations](figures/03_correlations.png)
![05_apprentissage](figures/05_apprentissage.png)
![05_neurones](figures/05_neurones.png)
![06_4plot_C6H6](figures/06_4plot_C6H6.png)
![06_4plot_CO](figures/06_4plot_CO.png)
![06_4plot_NO2](figures/06_4plot_NO2.png)
![06_4plot_NOx](figures/06_4plot_NOx.png)
![06_suivi](figures/06_suivi.png)
![07_supervision_C6H6](figures/07_supervision_C6H6.png)
![07_supervision_CO](figures/07_supervision_CO.png)
![07_supervision_NO2](figures/07_supervision_NO2.png)
![07_supervision_NOx](figures/07_supervision_NOx.png)