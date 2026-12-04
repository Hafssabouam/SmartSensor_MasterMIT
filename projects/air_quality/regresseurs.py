
"""Construction et alignement des variables du capteur logiciel."""

import pandas as pd


def construire_regresseurs(X: pd.DataFrame, retards=(0,)):
    """Construit les entrées avec une liste ou un dictionnaire de retards."""

    colonnes = {}

    if isinstance(retards, dict):
        specifications = retards
    else:
        specifications = {nom: retards for nom in X.columns}

    for nom, liste_retards in specifications.items():

        if nom not in X.columns:
            raise ValueError(f"Colonne inconnue : {nom}")

        for retard in liste_retards:

            if not isinstance(retard, int) or retard < 0:
                raise ValueError(f"Retard invalide : {retard}")

            colonnes[f"{nom}(k-{retard})"] = X[nom].shift(retard)

    return pd.DataFrame(colonnes, index=X.index)


def aligner(R: pd.DataFrame, cible):
    """Aligne les régresseurs et une ou plusieurs cibles."""

    donnees = pd.concat([R, cible], axis=1).dropna()

    return donnees[R.columns], donnees[cible.columns] if isinstance(
        cible, pd.DataFrame
    ) else donnees[cible.name]


def aligner_gaz(R: pd.DataFrame, cible: pd.Series):
    """Aligne indépendamment les données d'un gaz."""

    donnees = pd.concat(
        [R, cible.rename("cible")],
        axis=1
    ).dropna()

    return donnees[R.columns], donnees["cible"]


def decouper_chrono(index, fraction_train=0.55, fraction_validation=0.20):
    """Découpage chronologique apprentissage, validation et contrôle."""

    n = len(index)

    if not 0 < fraction_train < 1:
        raise ValueError("Fraction train invalide.")

    if not 0 < fraction_validation < 1:
        raise ValueError("Fraction validation invalide.")

    if fraction_train + fraction_validation >= 1:
        raise ValueError("Somme des fractions invalide.")

    i_train = int(n * fraction_train)
    i_validation = int(n * (fraction_train + fraction_validation))

    return (
        index[:i_train],
        index[i_train:i_validation],
        index[i_validation:]
    )
