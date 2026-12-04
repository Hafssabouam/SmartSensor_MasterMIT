# Capteur logiciel « qualité de l'air » (Smart Sensors, Master MIT, ENSAM)

Un seul capteur logiciel, un seul jeu de données (AirQuality, UCI, 9357 heures, 10/03/2004 -> 04/04/2005).
Il reçoit 8 mesures bon marché (5 capteurs chimiques PT08.S1 à S5, température T, humidité RH et AH)
et estime ENSEMBLE les 4 gaz de l'analyseur de référence : CO, benzène (C6H6), NOx et NO2.

## Lancer

    pip install -r requirements.txt
    python verifier.py            # les 7 points de contrôle : doit afficher "Étape 7 : OK"
    python main.py                # résultats dans resultats/qualite_air_graine_<graine>/
    python campagne.py            # robustesse sur les graines de tous les membres (resultats/campagne.md)

Avant de rendre : dans config.py, remplacer GRAINE et GRAINES_GROUPE par vos numéros d'étudiant.
(Les valeurs 2024101 à 2024103 sont des exemples.)

## Les étapes en mots simples

| Étape | Fichier | Ce que ça fait | Pourquoi |
|---|---|---|---|
| 1. Données | donnees.py | Lit le fichier sans rien modifier. Le code d'erreur de la station est -200. | Voir les défauts bruts avant de nettoyer. |
| 2. Nettoyage | pretraitement.py | -200 -> NaN, détection des valeurs aberrantes (3 sigma, Hampel, Hampel glissant), trous de 1 à 3 heures comblés par interpolation, trous longs laissés vides. | Une seule valeur -200 ruine un modèle. On ne remplit pas ce qu'on n'a pas mesuré. |
| 3. Régresseurs | regresseurs.py | Construit la matrice d'entrées (retard 0 : à Ts = 1 h les capteurs répondent dans l'heure), écarte les lignes incomplètes, découpe dans l'ordre du temps : 55 % apprentissage, 20 % validation, 25 % contrôle. | Mélanger le temps donnerait un score trop beau (fuite d'information). |
| 4. Linéaire | modeles.py | Droite de référence par moindres carrés. | Un réseau qui ne bat pas la droite ne sert à rien. |
| 5. MLP | modeles.py | Réseau à une couche cachée, arrêt anticipé sur la validation, nombre de neurones choisi sur la validation. | Capter les non-linéarités sans surapprendre. |
| 6. Validation | validation.py | R, RMSE, MAE, biais sur le bloc de contrôle, tableau de critères fixés AVANT, résidus (4-plot), essai de sensibilité. | Le contrôle ne sert qu'au verdict final, une seule fois. |
| 7. Supervision | supervision.py | CUSUM : compare l'analyseur au capteur logiciel, déclare une panne si l'écart persiste, publie alors l'estimation. | C'est le but : remplacer l'analyseur quand il tombe en panne. |
| 8. Amélioration | modeles.py (Ensemble) | Moyenne de 5 réseaux (graines différentes), comparaison chiffrée avant / après. | Chap. 13, niveau 1. |
| 9. Rapport | main.py | Écrit metriques.json, rapport.md et les figures. | Tout se régénère avec une commande. |

## Résultats (graine 2024101, bloc de contrôle du 11/01/2005 au 04/04/2005)

Modèle retenu sur la validation : MLP à 24 neurones (8-24-4, 316 paramètres, 4061 lignes d'apprentissage).

| Gaz | R | RMSE (exigence) | Critères de précision | Verdict |
|---|---:|---|---|---|
| CO | 0.916 | 0.58 mg/m3 (<= 0.50) | 3/4 | NON VALIDÉ |
| C6H6 | 0.995 | 1.34 ug/m3 (<= 1.5) | 4/4 | VALIDÉ |
| NOx | 0.944 | 117.7 ppb (<= 60) | 2/4 | NON VALIDÉ |
| NO2 | 0.855 | 58.5 ug/m3 (<= 25) | 0/4 | NON VALIDÉ |

Sur 3 graines (campagne.md), le benzène est validé 3 fois sur 3 ; CO, NOx et NO2 ne le sont jamais.

## Pourquoi NOx et NO2 échouent (à expliquer dans le rapport)

Le contrôle est l'hiver 2005, l'apprentissage va de mars à octobre 2004 : le régime a changé.
Moyennes par bloc (apprentissage / validation / contrôle) :
NOx 158 / 385 / 312 ppb ; NO2 94 / 120 / 142 ug/m3 ; PT08.S4 1625 / 1314 / 1137 ; température 22.8 / 12.5 / 10.1 C.
Le modèle sous-estime systématiquement les concentrations (biais NOx 85 ppb, NO2 51 ug/m3 pour des RMSE
de 118 et 58) : c'est une dérive saisonnière et/ou un vieillissement des capteurs chimiques, pas un
bruit aléatoire. Les critères n'ont pas été modifiés après coup (règle d'or du tutoriel).
Pistes (non réalisées) : réapprendre périodiquement sur les données récentes, ajouter la température
comme variable de correction, caler le biais sur les dernières heures où l'analyseur est sain.

## Ce qui diffère du tutoriel (à dire à la soutenance)

- Données réelles à la place du simulateur : il n'y a ni y_vrai, ni masques, ni évènements réels.
  L'évaluation se fait contre la mesure de l'analyseur, en écartant les points réparés ou retirés.
- Pas de précision / rappel du nettoyage (pas de masques) : on compte seulement les points signalés.
- L'essai en échelon (qui exige le simulateur) est remplacé par un essai de sensibilité : +1 écart-type
  sur le capteur principal, les autres entrées figées. Résultat : CO et C6H6 OK ; NOx (gain +16.9, attendu
  négatif) et NO2 (gain -16.6, attendu positif) en ÉCHEC. Les signes attendus sont des hypothèses écrites
  avant le résultat ; les autres capteurs étant très corrélés, ce test est limité.
- Les pannes de l'analyseur (maintenance, biais, dérive, gel) sont SIMULÉES sur la mesure réelle ;
  « RMSE publié » se compare à l'analyseur avant injection, pas à une vérité terrain.
- Un seul modèle à 4 sorties : les lignes où un seul des 4 gaz manque sont écartées (7384 lignes valides sur 9357).
- Supervision faible : le seuil h est élevé (validation agitée) donc le biais n'est détecté qu'après
  43 à 158 heures selon le gaz et la graine (49 à 109 h pour la graine 2024101), et NO2 donne une fausse alarme sans panne (échantillon 760).
- Corrélation croisée : maximum au retard 0 pour CO, C6H6 et NO2 (retards nuls justifiés) ; pour NOx il
  tombe à d = 7 h, signe d'un effet de la dynamique atmosphérique à examiner.
