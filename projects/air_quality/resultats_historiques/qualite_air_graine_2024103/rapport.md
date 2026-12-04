# Rapport - Capteur logiciel qualité de l'air - graine 2024103

Données réelles AirQuality (UCI), 9357 heures. Blocs : 4061 / 1477 / 1846 lignes (apprentissage / validation / contrôle). Modèle retenu sur la validation : **MLP** (16 neurones cachés).

## Précision sur le bloc de contrôle

| Gaz | Modèle | R | RMSE | MAE | biais |
|---|---|---:|---:|---:|---:|
| CO (mg/m3) | Linéaire | 0.918 | 0.6857 | 0.563 | 0.423 |
| CO (mg/m3) | MLP | 0.908 | 0.6178 | 0.4437 | -0.238 |
| CO (mg/m3) | Moyenne de réseaux | 0.913 | 0.5916 | 0.4112 | -0.17 |
| C6H6 (ug/m3) | Linéaire | 0.992 | 3.06 | 2.873 | 2.87 |
| C6H6 (ug/m3) | MLP | 0.989 | 1.031 | 0.7155 | -0.174 |
| C6H6 (ug/m3) | Moyenne de réseaux | 0.995 | 0.9031 | 0.6192 | -0.195 |
| NOx (ppb) | Linéaire | 0.921 | 140 | 102.9 | 98 |
| NOx (ppb) | MLP | 0.933 | 81.13 | 61.46 | 30.8 |
| NOx (ppb) | Moyenne de réseaux | 0.937 | 110 | 74.62 | 67.6 |
| NO2 (ug/m3) | Linéaire | 0.805 | 58.48 | 50.17 | 49.7 |
| NO2 (ug/m3) | MLP | 0.789 | 66.06 | 57.19 | 56.2 |
| NO2 (ug/m3) | Moyenne de réseaux | 0.810 | 65.21 | 56.2 | 55.7 |

## Critères d'acceptation (fixés avant les résultats)

### CO

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9083 | >= 0.9 | OK |
| RMSE | 0.6178 | <= 0.5 | ÉCHEC |
| Gain RMSE vs linéaire | 1.11 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.1752 | <= 0.2 | OK |

### C6H6

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9892 | >= 0.9 | OK |
| RMSE | 1.031 | <= 1.5 | OK |
| Gain RMSE vs linéaire | 2.967 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.02607 | <= 0.2 | OK |

### NOx

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9332 | >= 0.9 | OK |
| RMSE | 81.13 | <= 60.0 | ÉCHEC |
| Gain RMSE vs linéaire | 1.725 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.1479 | <= 0.2 | OK |

### NO2

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.7893 | >= 0.9 | ÉCHEC |
| RMSE | 66.06 | <= 25.0 | ÉCHEC |
| Gain RMSE vs linéaire | 0.8852 | >= 1.05 | ÉCHEC |
| |biais| / écart-type de y | 1.107 | <= 0.2 | ÉCHEC |


## Supervision (pannes simulées sur la mesure de l'analyseur)

| Gaz | Fausse alarme sans panne | Panne | Détectée | Délai (h) | RMSE publié | RMSE analyseur seul |
|---|---|---|---|---:|---:|---:|
| CO | non | maintenance | oui | 0 | 0.5001 | - |
| CO | non | biais | oui | 145 | 1.174 | 1.688 |
| CO | non | derive | oui | 228 | 1.138 | 2.342 |
| CO | non | gel | oui | 15 | 0.5021 | 1.555 |
| C6H6 | non | maintenance | oui | 0 | 1.247 | - |
| C6H6 | non | biais | oui | 43 | 1.487 | 2.623 |
| C6H6 | non | derive | oui | 97 | 1.259 | 3.324 |
| C6H6 | non | gel | oui | 15 | 1.246 | 6.99 |
| NOx | non | maintenance | oui | 0 | 75.87 | - |
| NOx | non | biais | oui | 51 | 154.7 | 343.5 |
| NOx | non | derive | oui | 116 | 101.5 | 477.2 |
| NOx | non | gel | oui | 15 | 77.18 | 250.1 |
| NO2 | OUI (éch. 759) | maintenance | oui | 0 | 76.15 | - |
| NO2 | OUI (éch. 759) | biais | oui | 64 | 93.13 | 130.1 |
| NO2 | OUI (éch. 759) | derive | oui | 118 | 74.43 | 180.8 |
| NO2 | OUI (éch. 759) | gel | oui | 15 | 74.68 | 65.29 |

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