# Rapport de synthèse — CH₄

Prévision du maximum de concentration dans les trois prochaines minutes. Voir README pour les hypothèses et limites.

## Données

13 368 lignes, 8 colonnes, aucune valeur manquante. 6 897 lignes répétées conservées. Train 9 351, Validation 1 999, Test interne 2 006; 12 lignes exclues aux frontières.

## Modèles

MLP [7, 5, 1], meilleure époque 19. Sélection sur Validation.

| Modèle | R² | RMSE (% CH₄) | MAE (% CH₄) | Rappel haut |
|---|---:|---:|---:|---:|
| Lineaire | 0.8530 | 0.07119 | 0.04953 | 49.21% |
| MLP | 0.8065 | 0.08168 | 0.05933 | 70.63% |
| Persistance | 0.8198 | 0.07881 | 0.03719 | 49.21% |

La régression linéaire obtient la plus faible RMSE sur le test interne. Le MLP satisfait trois critères sur quatre, mais pas le gain minimal par rapport au linéaire. Aucun changement de modèle après évaluation.

## Supervision

| Scénario | Alarme dans la fenêtre | Délai (lignes) |
|---|---|---|
| normal | Non | — |
| maintenance | Oui | 0 |
| biais | Non | — |
| derive | Non | — |
| gel | Oui | 182 |

Le biais et la dérive ne sont pas détectés dans la fenêtre simulée. La maintenance est signalée par absence de référence. La supervision reste expérimentale.

## Figures

![cible_train](../etape1/cible_train.png)

![correlations](../etape1/correlations.png)

![alertes](../etape2/alertes.png)

![retards](../etape3/retards.png)

![validation](../etape4/validation.png)

![apprentissage](../etape5/apprentissage.png)

![comparaison](../etape6/comparaison.png)

![residus_lineaire](../etape6/residus_lineaire.png)

![residus_mlp](../etape6/residus_mlp.png)

![biais](../etape7/biais.png)

![derive](../etape7/derive.png)

![gel](../etape7/gel.png)

![maintenance](../etape7/maintenance.png)

![normal](../etape7/normal.png)
