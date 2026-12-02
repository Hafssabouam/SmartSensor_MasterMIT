
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DOSSIER_RESULTATS = BASE_DIR / "resultats"


def charger_resultats():
    fichier_predictions = DOSSIER_RESULTATS / "predictions_oof.csv"
    fichier_performances = DOSSIER_RESULTATS / "performances_globales.csv"

    if not fichier_predictions.exists():
        raise FileNotFoundError(
            "predictions_oof.csv introuvable. Lancez modeles.py d'abord."
        )

    if not fichier_performances.exists():
        raise FileNotFoundError(
            "performances_globales.csv introuvable. Lancez modeles.py d'abord."
        )

    predictions = pd.read_csv(fichier_predictions)
    performances = pd.read_csv(fichier_performances)

    return predictions, performances


def tracer_reel_vs_prediction(predictions):

    for cible in predictions["Cible"].unique():

        donnees_cible = predictions[
            predictions["Cible"] == cible
        ]

        for modele in donnees_cible["Modele"].unique():

            donnees = donnees_cible[
                donnees_cible["Modele"] == modele
            ]

            plt.figure(figsize=(7, 5))

            plt.scatter(
                donnees["Valeur_reelle"],
                donnees["Prediction"],
                alpha=0.7
            )

            minimum = min(
                donnees["Valeur_reelle"].min(),
                donnees["Prediction"].min()
            )

            maximum = max(
                donnees["Valeur_reelle"].max(),
                donnees["Prediction"].max()
            )

            plt.plot(
                [minimum, maximum],
                [minimum, maximum],
                linestyle="--"
            )

            plt.xlabel("Valeur reelle")
            plt.ylabel("Prediction")
            plt.title(f"{modele} - {cible}")
            plt.grid(True)

            nom_fichier = f"reel_vs_prediction_{modele}_{cible}.png"
            nom_fichier = nom_fichier.replace(" ", "_")

            plt.tight_layout()
            plt.savefig(DOSSIER_RESULTATS / nom_fichier, dpi=300)
            plt.close()


def tracer_comparaison_performances(performances):

    for metrique in ["MAE_global", "RMSE_global", "R2_global"]:

        for cible in performances["Cible"].unique():

            donnees = performances[
                performances["Cible"] == cible
            ]

            plt.figure(figsize=(7, 5))

            plt.bar(
                donnees["Modele"],
                donnees[metrique]
            )

            plt.xlabel("Modele")
            plt.ylabel(metrique)
            plt.title(f"Comparaison {metrique} - {cible}")
            plt.xticks(rotation=15)
            plt.grid(axis="y")

            nom_fichier = f"comparaison_{metrique}_{cible}.png"

            plt.tight_layout()
            plt.savefig(DOSSIER_RESULTATS / nom_fichier, dpi=300)
            plt.close()


def tracer_distribution_erreurs(predictions):

    for cible in predictions["Cible"].unique():

        donnees = predictions[
            predictions["Cible"] == cible
        ]

        plt.figure(figsize=(8, 5))

        for modele in donnees["Modele"].unique():

            valeurs = donnees[
                donnees["Modele"] == modele
            ]["Erreur"]

            plt.hist(
                valeurs,
                bins=15,
                alpha=0.5,
                label=modele
            )

        plt.xlabel("Erreur (valeur reelle - prediction)")
        plt.ylabel("Frequence")
        plt.title(f"Distribution des erreurs - {cible}")
        plt.legend()
        plt.grid(True)

        nom_fichier = f"distribution_erreurs_{cible}.png"

        plt.tight_layout()
        plt.savefig(DOSSIER_RESULTATS / nom_fichier, dpi=300)
        plt.close()


def generer_figures():

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)

    predictions, performances = charger_resultats()

    tracer_reel_vs_prediction(predictions)
    tracer_comparaison_performances(performances)
    tracer_distribution_erreurs(predictions)

    print("\n=== FIGURES GENEREES AVEC SUCCES ===")

    for fichier in DOSSIER_RESULTATS.glob("*.png"):
        print(fichier.name)


if __name__ == "__main__":
    generer_figures()
