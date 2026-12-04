
import pandas as pd
import config


def charger_donnees():
    """Charge le dataset actif depuis config.py."""

    if not config.DATASET.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {config.DATASET}"
        )

    return pd.read_csv(config.DATASET)


def verifier_colonnes(df):
    """Verifie la presence des colonnes necessaires."""

    colonnes_requises = (
        config.CAPTEURS
        + config.CIBLES
        + config.META
    )

    colonnes_absentes = [
        col for col in colonnes_requises
        if col not in df.columns
    ]

    if colonnes_absentes:
        raise ValueError(
            f"Colonnes absentes : {colonnes_absentes}"
        )


def trier_chronologiquement(donnees):
    """Trie les donnees selon les blocs chronologiques."""

    ordre_batches = {}

    numero = 0

    for batches in config.BLOCS.values():
        for batch in batches:
            ordre_batches[batch] = numero
            numero += 1

    batches_inconnus = (
        set(donnees["batch"].dropna().unique())
        - set(ordre_batches.keys())
    )

    if batches_inconnus:
        raise ValueError(
            f"Batches non configures : {batches_inconnus}"
        )

    if donnees["exp"].isna().any():
        raise ValueError(
            "La colonne exp contient des valeurs manquantes."
        )

    donnees = donnees.copy()

    donnees["_ordre_batch"] = donnees["batch"].map(
        ordre_batches
    )

    donnees = donnees.sort_values(
        by=["_ordre_batch", "exp"]
    )

    donnees = donnees.drop(
        columns=["_ordre_batch"]
    )

    return donnees.reset_index(drop=True)


def preparer_donnees(df):
    """Nettoie et prepare X, y et les metadonnees."""

    verifier_colonnes(df)

    colonnes_utiles = (
        config.CAPTEURS
        + config.CIBLES
        + config.META
    )

    donnees = df[colonnes_utiles].copy()

    # Conversion des variables numeriques
    colonnes_numeriques = (
        config.CAPTEURS
        + config.CIBLES
        + ["exp"]
    )

    for colonne in colonnes_numeriques:
        donnees[colonne] = pd.to_numeric(
            donnees[colonne],
            errors="coerce"
        )

    # Remplacement des valeurs infinies
    donnees[colonnes_numeriques] = donnees[
        colonnes_numeriques
    ].replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    # Suppression des lignes invalides
    donnees = donnees.dropna(
        subset=colonnes_numeriques
    ).copy()

    # Tri chronologique
    donnees = trier_chronologiquement(donnees)

    # Separation des variables
    X = donnees[config.CAPTEURS].copy()
    y = donnees[config.CIBLES].copy()
    meta = donnees[config.META].copy()

    return X, y, meta


def preparer_dataset():
    """Charge, nettoie et prepare le dataset actif."""

    df = charger_donnees()

    X, y, meta = preparer_donnees(df)

    print("=== PRETRAITEMENT DES DONNEES ===")

    print("Dataset :", config.DATASET)
    print("Nombre de lignes originales :", len(df))
    print("Nombre de lignes conservees :", len(X))
    print("Nombre de capteurs :", X.shape[1])
    print("Nombre de cibles :", y.shape[1])
    print("Nombre de metadonnees :", meta.shape[1])

    print("\n=== ORDRE CHRONOLOGIQUE ===")
    print(
        meta.groupby("batch", sort=False)["exp"]
        .agg(["count", "min", "max"])
    )

    print("\n=== ENTREES (X) ===")
    print(X.head())

    print("\n=== CIBLES (y) ===")
    print(y.head())

    print("\n=== METADONNEES ===")
    print(meta.head())

    return X, y, meta


if __name__ == "__main__":
    preparer_dataset()
