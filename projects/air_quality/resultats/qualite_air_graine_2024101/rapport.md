# Rapport AirQuality — révision

Seuils originaux conservés. Sélection par RMSE validation uniquement. Contrôle historique déjà consulté dans le projet original : une nouvelle campagne indépendante est nécessaire pour une validation prospective.

| Gaz | Modèle | R | RMSE | Verdict |
|---|---|---:|---:|---|
| CO | Boosting 3 dynamique | 0.9171 | 0.5501 | NON VALIDÉ |
| C6H6 | Ridge polynomial 2 statique | 0.9999 | 0.2087 | VALIDÉ |
| NOx | Ridge polynomial 2 dynamique | 0.8612 | 112.0452 | NON VALIDÉ |
| NO2 | Linéaire | 0.8110 | 57.6442 | NON VALIDÉ |

## CO

                  critere   valeur exigence    ok
R sur le bloc de contrôle 0.917071   >= 0.9  True
                     RMSE 0.550056   <= 0.5 False
    Gain RMSE vs linéaire 1.212356  >= 1.05  True
|biais| / écart-type de y 0.071609   <= 0.2  True

{'disponible': True, 'parametres': {'mu': 0.08583619854862501, 'sigma': 0.33975053511217046, 'k': 1.0, 'h': 223.4212933656269, 'z_max': 3.0}, 'scenarios': {'normal': {'alarme': None, 'basculements': 0, 'detecte': None}, 'maintenance': {'alarme': None, 'basculements': 54, 'detecte': True}, 'biais': {'alarme': None, 'basculements': 1, 'detecte': False}, 'derive': {'alarme': None, 'basculements': 0, 'detecte': False}, 'gel': {'alarme': 32, 'basculements': 39, 'detecte': True}}, 'n': 71}

## C6H6

                  critere    valeur exigence   ok
R sur le bloc de contrôle  0.999868   >= 0.9 True
                     RMSE  0.208734   <= 1.5 True
    Gain RMSE vs linéaire 10.455542  >= 1.05 True
|biais| / écart-type de y  0.019246   <= 0.2 True

{'disponible': True, 'parametres': {'mu': -0.006818519597574735, 'sigma': 0.139218875010032, 'k': 1.0, 'h': 169.87201497914117, 'z_max': 3.0}, 'scenarios': {'normal': {'alarme': None, 'basculements': 0, 'detecte': None}, 'maintenance': {'alarme': None, 'basculements': 497, 'detecte': True}, 'biais': {'alarme': 249, 'basculements': 416, 'detecte': True}, 'derive': {'alarme': 465, 'basculements': 197, 'detecte': True}, 'gel': {'alarme': 180, 'basculements': 495, 'detecte': True}}, 'n': 662}

## NOx

                  critere     valeur exigence    ok
R sur le bloc de contrôle   0.861164   >= 0.9 False
                     RMSE 112.045207  <= 60.0 False
    Gain RMSE vs linéaire   1.231179  >= 1.05  True
|biais| / écart-type de y   0.159645   <= 0.2  True

{'disponible': True, 'parametres': {'mu': 17.54232610579642, 'sigma': 77.03504050786228, 'k': 1.0, 'h': 147.9025000137253, 'z_max': 3.0}, 'scenarios': {'normal': {'alarme': None, 'basculements': 0, 'detecte': None}, 'maintenance': {'alarme': None, 'basculements': 435, 'detecte': True}, 'biais': {'alarme': 192, 'basculements': 396, 'detecte': True}, 'derive': {'alarme': 262, 'basculements': 317, 'detecte': True}, 'gel': {'alarme': 159, 'basculements': 420, 'detecte': True}}, 'n': 579}

## NO2

                  critere    valeur exigence    ok
R sur le bloc de contrôle  0.810997   >= 0.9 False
                     RMSE 57.644205  <= 25.0 False
    Gain RMSE vs linéaire  1.000000  >= 1.05 False
|biais| / écart-type de y  0.946837   <= 0.2 False

{'disponible': True, 'parametres': {'mu': 19.108305490377035, 'sigma': 23.9754833124883, 'k': 1.0, 'h': 225.32621179507993, 'z_max': 3.0}, 'scenarios': {'normal': {'alarme': None, 'basculements': 0, 'detecte': None}, 'maintenance': {'alarme': None, 'basculements': 435, 'detecte': True}, 'biais': {'alarme': 251, 'basculements': 340, 'detecte': True}, 'derive': {'alarme': 352, 'basculements': 227, 'detecte': True}, 'gel': {'alarme': 159, 'basculements': 420, 'detecte': True}}, 'n': 579}