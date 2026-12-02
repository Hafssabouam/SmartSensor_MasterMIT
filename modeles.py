
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pretraitement import preparer_dataset
from regresseurs import creer_regresseurs
from validation import creer_folds


BASE_DIR = Path(__file__).resolve().parent
DOSSIER_RESULTATS = BASE_DIR / "resultats"


def evaluer_modeles():
    """Evalue les modeles et sauvegarde les predictions hors-echantillon."""

    X, y, meta = preparer_dataset()
    modeles = creer_regresseurs()
    folds = creer_folds(X, y, meta)

    resultats = []
    predictions_globales = {}
    details_predictions = []

    for nom in modeles:
        predictions_globales[nom] = {
            cible: np.full(len(y), np.nan)
            for cible in y.columns
        }

    for numero, (train_idx, test_idx) in enumerate(folds, start=1):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        meta_test = meta.iloc[test_idx]

        for nom, modele_base in modeles.items():

            for cible in y.columns:

                modele = clone(modele_base)
                modele.fit(X_train, y_train[cible])

                predictions = modele.predict(X_test)

                predictions_globales[nom][cible][test_idx] = predictions

                resultats.append({
                    "Fold": numero,
                    "Batch_test": meta_test["batch"].iloc[0],
                    "Modele": nom,
                    "Cible": cible,
                    "MAE": mean_absolute_error(
                        y_test[cible], predictions
                    ),
                    "RMSE": np.sqrt(
                        mean_squared_error(y_test[cible], predictions)
                    )
                })

                for position, prediction in enumerate(predictions):

                    valeur_reelle = y_test[cible].iloc[position]

                    details_predictions.append({
                        "Experiment": meta_test["exp"].iloc[position],
                        "Batch": meta_test["batch"].iloc[position],
                        "Gas": meta_test["gas"].iloc[position],
                        "Modele": nom,
                        "Cible": cible,
                        "Valeur_reelle": valeur_reelle,
                        "Prediction": prediction,
                        "Erreur": valeur_reelle - prediction,
                        "Erreur_absolue": abs(
                            valeur_reelle - prediction
                        )
                    })

    df_folds = pd.DataFrame(resultats)
    df_predictions = pd.DataFrame(details_predictions)

    resume_global = []

    for nom, cibles in predictions_globales.items():

        for cible, predictions in cibles.items():

            resume_global.append({
                "Modele": nom,
                "Cible": cible,
                "MAE_global": mean_absolute_error(y[cible], predictions),
                "RMSE_global": np.sqrt(
                    mean_squared_error(y[cible], predictions)
                ),
                "R2_global": r2_score(y[cible], predictions)
            })

    df_global = pd.DataFrame(resume_global)

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)

    df_folds.to_csv(
        DOSSIER_RESULTATS / "resultats_folds.csv",
        index=False
    )

    df_predictions.to_csv(
        DOSSIER_RESULTATS / "predictions_oof.csv",
        index=False
    )

    df_global.to_csv(
        DOSSIER_RESULTATS / "performances_globales.csv",
        index=False
    )

    print("\n=== RESULTATS GLOBAUX ===")
    print(df_global.round(4).to_string(index=False))

    print("\n=== NOMBRE DE PREDICTIONS ===")
    print(len(df_predictions))

    print("\n=== FICHIERS ENREGISTRES ===")
    print("resultats_folds.csv")
    print("predictions_oof.csv")
    print("performances_globales.csv")

    return df_folds, df_predictions, df_global


if __name__ == "__main__":
    evaluer_modeles()
