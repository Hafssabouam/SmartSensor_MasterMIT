# AirQuality — projet révisé

Windows PowerShell, Python 3.11 ou 3.12 :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python verifier.py
python -m streamlit run app.py
```

Résultats dans `resultats/qualite_air_graine_2024101`. Les anciens résultats sont archivés dans `resultats_historiques` et l'ancien script dans `main_original.py`.

La révision compare régression linéaire, MLP, Ridge polynomial, boosting et ExtraTrees avec entrées statiques ou retards causaux. Les frontières chronologiques historiques sont conservées; les lignes sans entrées actuelles valides sont exclues, les retards manquants remplacés par la mesure actuelle. Aucun gaz de référence n'est une entrée. Les seuils d'origine restent inchangés. Les prédictions sont bornées à zéro. Les modèles sont choisis uniquement par RMSE validation. Le contrôle historique a déjà été consulté avant cette révision: ce n'est pas un nouveau test aveugle. Les résultats ne constituent pas une certification industrielle. La supervision est un rejeu expérimental sur un segment contigu avec défauts simulés, pas une validation sur des pannes réelles. L'ensemble historique n'est pas réentraîné dans cette révision. L'interface Streamlit originale est conservée; son exécution interactive n'a pas été testée.
