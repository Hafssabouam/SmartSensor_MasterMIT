# Rapport - Capteur logiciel AirQuality

Graine : 2024101

Modèles indépendants entraînés pour chaque gaz.

| Gaz | Modèle retenu | R | RMSE | MAE | Verdict |
|---|---|---:|---:|---:|---|
| CO | MLP | 0.9059 | 0.6348 | 0.4592 | NON VALIDÉ |
| C6H6 | MLP | 0.9999 | 0.1094 | 0.0755 | VALIDÉ |
| NOx | MLP | 0.9347 | 96.4014 | 67.8820 | NON VALIDÉ |
| NO2 | MLP | 0.8327 | 57.5810 | 49.2696 | NON VALIDÉ |

## Critères d'acceptation

### CO

[{'critere': 'R sur le bloc de contrôle', 'valeur': 0.9058718868791915, 'exigence': '>= 0.9', 'ok': True}, {'critere': 'RMSE', 'valeur': 0.6348194671009755, 'exigence': '<= 0.5', 'ok': False}, {'critere': 'Gain RMSE vs linéaire', 'valeur': 1.059966340470954, 'exigence': '>= 1.05', 'ok': True}, {'critere': '|biais| / écart-type de y', 'valeur': 0.1944255672070854, 'exigence': '<= 0.2', 'ok': True}]

### C6H6

[{'critere': 'R sur le bloc de contrôle', 'valeur': 0.9998960082295868, 'exigence': '>= 0.9', 'ok': True}, {'critere': 'RMSE', 'valeur': 0.10943962378774998, 'exigence': '<= 1.5', 'ok': True}, {'critere': 'Gain RMSE vs linéaire', 'valeur': 24.922032337449316, 'exigence': '>= 1.05', 'ok': True}, {'critere': '|biais| / écart-type de y', 'valeur': 0.00010264884864412464, 'exigence': '<= 0.2', 'ok': True}]

### NOx

[{'critere': 'R sur le bloc de contrôle', 'valeur': 0.934691753165025, 'exigence': '>= 0.9', 'ok': True}, {'critere': 'RMSE', 'valeur': 96.40136874616489, 'exigence': '<= 60.0', 'ok': False}, {'critere': 'Gain RMSE vs linéaire', 'valeur': 1.4484682375344395, 'exigence': '>= 1.05', 'ok': True}, {'critere': '|biais| / écart-type de y', 'valeur': 0.26426641245652294, 'exigence': '<= 0.2', 'ok': False}]

### NO2

[{'critere': 'R sur le bloc de contrôle', 'valeur': 0.8326894844721819, 'exigence': '>= 0.9', 'ok': False}, {'critere': 'RMSE', 'valeur': 57.58104498640513, 'exigence': '<= 25.0', 'ok': False}, {'critere': 'Gain RMSE vs linéaire', 'valeur': 1.0064552634855735, 'exigence': '>= 1.05', 'ok': False}, {'critere': '|biais| / écart-type de y', 'valeur': 0.9472034838304, 'exigence': '<= 0.2', 'ok': False}]


## Verdict global

**NON VALIDÉ**