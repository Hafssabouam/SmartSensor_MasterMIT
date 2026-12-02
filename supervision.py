
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOSSIER_RESULTATS = BASE_DIR / "resultats"


def charger_resultats():
    fichiers = [
        "predictions_oof.csv",
        "performances_globales.csv",
        "resultats_folds.csv"
    ]

    for fichier in fichiers:
        chemin = DOSSIER_RESULTATS / fichier
        if not chemin.exists():
            raise FileNotFoundError(
                f"{fichier} introuvable. Lancez modeles.py d'abord."
            )

    predictions = pd.read_csv(
        DOSSIER_RESULTATS / "predictions_oof.csv"
    )
    performances = pd.read_csv(
        DOSSIER_RESULTATS / "performances_globales.csv"
    )
    folds = pd.read_csv(
        DOSSIER_RESULTATS / "resultats_folds.csv"
    )

    return predictions, performances, folds


def analyser_erreurs_par_batch(predictions):
    resultats = (
        predictions.groupby(
            ["Batch", "Modele", "Cible"]
        )
        .agg(
            MAE=("Erreur_absolue", "mean"),
            RMSE=("Erreur", lambda x: (x.pow(2).mean()) ** 0.5),
            Nombre_experiences=("Erreur", "count")
        )
        .reset_index()
    )

    return resultats


def identifier_meilleurs_modeles(performances):
    meilleurs = (
        performances.sort_values("MAE_global")
        .groupby("Cible")
        .first()
        .reset_index()
    )

    return meilleurs[["Cible", "Modele", "MAE_global", "RMSE_global", "R2_global"]]


def generer_supervision():
    predictions, performances, folds = charger_resultats()

    erreurs_batch = analyser_erreurs_par_batch(predictions)
    meilleurs = identifier_meilleurs_modeles(performances)

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)

    erreurs_batch.to_csv(
        DOSSIER_RESULTATS / "supervision_par_batch.csv",
        index=False
    )

    meilleurs.to_csv(
        DOSSIER_RESULTATS / "meilleurs_modeles.csv",
        index=False
    )

    print("\n=== SUPERVISION PAR BATCH ===")
    print(erreurs_batch.round(4).to_string(index=False))

    print("\n=== MEILLEURS MODELES PAR CIBLE ===")
    print(meilleurs.round(4).to_string(index=False))

    print("\n=== NOMBRE DE FOLDS ===")
    print(folds["Fold"].nunique())

    print("\n=== FICHIERS GENERES ===")
    print("supervision_par_batch.csv")
    print("meilleurs_modeles.csv")


if __name__ == "__main__":
    generer_supervision()
