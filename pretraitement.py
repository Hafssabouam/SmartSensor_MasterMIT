
from pathlib import Path

import pandas as pd


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "data" / "raw" / "undermodilation.csv"


# Variables d'entrée : les 16 capteurs
COLONNES_CAPTEURS = [
    f"S{i}_max" for i in range(1, 17)
]

# Variables à prédire
COLONNES_CIBLES = [
    "ace_conc",
    "eth_conc"
]

# Métadonnées conservées pour l'analyse
COLONNES_META = [
    "exp",
    "batch",
    "gas",
    "lab",
    "col"
]


def charger_donnees():
    """Charge le dataset original."""
    if not DATASET.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATASET}"
        )

    return pd.read_csv(DATASET)


def verifier_colonnes(df):
    """Vérifie la présence des colonnes nécessaires."""
    colonnes_requises = (
        COLONNES_CAPTEURS
        + COLONNES_CIBLES
        + COLONNES_META
    )

    colonnes_absentes = [
        col for col in colonnes_requises
        if col not in df.columns
    ]

    if colonnes_absentes:
        raise ValueError(
            f"Colonnes absentes : {colonnes_absentes}"
        )


def preparer_donnees(df):
    """Prépare les entrées, les cibles et les métadonnées."""
    verifier_colonnes(df)

    donnees = df[
        COLONNES_CAPTEURS
        + COLONNES_CIBLES
        + COLONNES_META
    ].copy()

    # Vérification des valeurs numériques
    colonnes_numeriques = (
        COLONNES_CAPTEURS + COLONNES_CIBLES
    )

    donnees[colonnes_numeriques] = donnees[
        colonnes_numeriques
    ].apply(pd.to_numeric, errors="coerce")

    # Remplacement des valeurs infinies par NaN
    donnees[colonnes_numeriques] = donnees[
        colonnes_numeriques
    ].replace([float("inf"), float("-inf")], pd.NA)

    # Suppression des lignes contenant des valeurs invalides
    donnees = donnees.dropna(
        subset=colonnes_numeriques
    ).copy()

    # Séparation des variables
    X = donnees[COLONNES_CAPTEURS].copy()
    y = donnees[COLONNES_CIBLES].copy()
    meta = donnees[COLONNES_META].copy()

    return X, y, meta


def preparer_dataset():
    """Charge et prépare le dataset complet."""
    df = charger_donnees()
    X, y, meta = preparer_donnees(df)

    print("=== PRETRAITEMENT DES DONNEES ===")
    print("Nombre de lignes originales :", len(df))
    print("Nombre de lignes conservees :", len(X))
    print("Nombre de capteurs :", X.shape[1])
    print("Nombre de cibles :", y.shape[1])
    print("Nombre de metadonnees :", meta.shape[1])

    print("\n=== ENTREES (X) ===")
    print(X.head())

    print("\n=== CIBLES (y) ===")
    print(y.head())

    print("\n=== METADONNEES ===")
    print(meta.head())

    return X, y, meta


if __name__ == "__main__":
    preparer_dataset()
