
"""Prétraitement des données AirQuality.
Traitement historique hors ligne : les méthodes centrées et l'interpolation
peuvent utiliser des observations futures.
"""

import numpy as np
import pandas as pd

TAG_INVALIDE = -200.0
K_MAD = 1.4826


def marquer_invalides(df: pd.DataFrame, tag: float = TAG_INVALIDE):
    """Remplace les codes d'erreur par NaN."""
    return df.astype(float).replace(tag, np.nan)


def regle_3sigma(x, k: float = 3.0):
    """Détection classique des valeurs aberrantes."""
    x = np.asarray(x, dtype=float)
    moyenne = np.nanmean(x)
    ecart_type = np.nanstd(x)

    if not np.isfinite(ecart_type) or ecart_type == 0:
        return np.zeros(len(x), dtype=bool)

    return np.abs(x - moyenne) > k * ecart_type


def hampel(x, k: float = 3.0):
    """Détection robuste avec médiane et MAD."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = K_MAD * np.nanmedian(np.abs(x - med))

    if not np.isfinite(mad) or mad == 0:
        return np.zeros(len(x), dtype=bool)

    return np.abs(x - med) > k * mad


def hampel_glissant(x, fenetre: int = 41, k: float = 6.0):
    """Hampel glissant centré : réservé au nettoyage historique hors ligne."""
    if fenetre < 3:
        raise ValueError("La fenêtre doit être au moins égale à 3.")

    s = pd.Series(np.asarray(x, dtype=float))

    med = s.rolling(
        window=fenetre,
        center=True,
        min_periods=5
    ).median()

    ecart = (s - med).abs()

    mad = K_MAD * ecart.rolling(
        window=fenetre,
        center=True,
        min_periods=5
    ).median()

    mad_global = K_MAD * np.nanmedian(
        np.abs(s.to_numpy() - np.nanmedian(s.to_numpy()))
    )

    plancher = max(
        0.5 * mad_global if np.isfinite(mad_global) else 0.0,
        1e-12
    )

    seuil = k * np.maximum(mad.to_numpy(), plancher)

    return (
        ecart.to_numpy() > seuil
    ) & np.isfinite(s.to_numpy())


def reparer(df: pd.DataFrame, longueur_max: int = 3):
    """Interpole uniquement les trous intérieurs de longueur limitée."""
    if longueur_max < 0:
        raise ValueError("longueur_max doit être positive.")

    sortie = df.copy()

    for col in sortie.columns:
        serie = sortie[col]
        manque = serie.isna()

        bloc = (manque != manque.shift()).cumsum()
        taille = manque.groupby(bloc).transform("sum")

        interp = serie.interpolate(
            method="linear",
            limit_area="inside"
        )

        court = manque & (taille <= longueur_max)
        sortie.loc[court, col] = interp.loc[court]

    return sortie


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les entrées du capteur logiciel."""
    propre = marquer_invalides(df)

    for col in propre.columns:
        masque = hampel_glissant(propre[col].to_numpy())

        propre.loc[masque, col] = np.nan

    return reparer(propre, longueur_max=3)


def compter_signales(detecte) -> int:
    """Compte les points signalés."""
    return int(np.asarray(detecte, dtype=bool).sum())
