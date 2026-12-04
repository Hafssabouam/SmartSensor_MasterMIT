# Soft Sensor — prévision CH₄ à 3 minutes

## Installation Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python verifier.py
```
Utiliser Python 3.11 ou 3.12. Les modèles joblib sont à charger uniquement depuis une source de confiance.

## Méthode et limites
Le fichier ARFF fourni contient seulement 13 368 lignes, malgré la mention de 5 728 instances test supplémentaires dans son en-tête. Le découpage interne suppose que l'ordre des lignes est temporel; aucun horodatage ne permet de le confirmer. Six lignes sont exclues avant chaque frontière pour limiter le chevauchement de la cible à trois minutes (six périodes de 30 s). Les répétitions sont conservées, car elles peuvent correspondre à des plateaux physiques. La définition exacte de DMM116 n'est pas documentée: son caractère causal doit être confirmé avant déploiement. Aucun nettoyage destructif ni données d'apprentissage artificielles.

Le CUSUM compare la prévision à la cible future lorsqu'elle devient disponible, et non à la mesure instantanée. Les scénarios modifient la référence future hors apprentissage; le délai indiqué est en lignes de rejeu, auquel s'ajoute le délai de disponibilité de la cible. Le scénario gel n'utilise pas de détecteur de gel dédié. La maintenance est détectée par absence de référence, non par CUSUM. Aucun remplacement de mesure de sécurité ni déploiement industriel n'est validé.

## Étapes
1. Chargement et exploration: audit, statistiques et corrélations.
2. Diagnostic 3 sigma et Hampel global/local; aucune correction injustifiée.
3. Sept régresseurs instantanés, étude des retards sur Train, découpage purgé.
4. Régression linéaire.
5. MLP tanh, Adam, standardisation Train, arrêt anticipé sur Validation.
6. Évaluation Test interne et référence de persistance MM116.
7. Supervision rétrospective et quatre perturbations simulées.
8. Synthèse et robustesse sur cinq graines supplémentaires.

Les critères sont pédagogiques, non réglementaires. Voir `resultats/etape8/rapport.md` et `metriques.json`. `verifier.py` vérifie notamment les partitions et les prédictions rechargées; ce n'est pas une validation industrielle exhaustive.

## Interface HTML
Après installation des dépendances, lancer `python app.py` puis ouvrir http://127.0.0.1:8000 dans Chrome. Le tableau de bord utilise FastAPI et HTML/CSS/JavaScript sans dépendance front-end externe. La supervision est un rejeu accéléré, pas une acquisition en direct.
