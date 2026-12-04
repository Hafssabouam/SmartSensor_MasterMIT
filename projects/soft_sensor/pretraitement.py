"""Détecteurs et réparation issus des pages 15–16 du tutoriel, adaptés au CO."""

import numpy as np
import pandas as pd

import config as cfg

K_MAD = 1.4826
DETECTEURS = ("3 sigma", "Hampel global", "Hampel glissant")


def marquer_invalides(df, tag=cfg.SENTINELLE_TUTORIEL):
    """Mettre en NaN les valeurs non numériques, infinies et la sentinelle."""
    return df.apply(pd.to_numeric, errors="coerce").replace([tag, np.inf, -np.inf], np.nan)


def regle_3sigma(x, k=3.0):
    x = np.asarray(x, dtype=float)
    valides = x[np.isfinite(x)]
    if not valides.size:
        return np.zeros(x.shape, dtype=bool)
    return np.abs(x - valides.mean()) > k * valides.std()


def hampel(x, k=3.0):
    x = np.asarray(x, dtype=float)
    valides = x[np.isfinite(x)]
    if not valides.size:
        return np.zeros(x.shape, dtype=bool)
    mediane = np.median(valides)
    mad = K_MAD * np.median(np.abs(valides - mediane))
    return np.abs(x - mediane) > k * max(mad, 1e-12)


def hampel_glissant(x, fenetre=41, k=6.0):
    """Appliquer la fenêtre centrée du tutoriel à un seul segment continu."""
    serie = pd.Series(np.asarray(x, dtype=float))
    mediane = serie.rolling(fenetre, center=True, min_periods=5).median()
    ecart = (serie - mediane).abs()
    mad = K_MAD * ecart.rolling(fenetre, center=True, min_periods=5).median()
    plancher = 0.5 * K_MAD * (serie - serie.median()).abs().median()
    return ecart.gt(k * mad.clip(lower=max(plancher, 1e-12))).to_numpy()


def segments_continus(donnees):
    """Borner les traitements locaux par expérience, partition et interruption."""
    reperes = donnees[[cfg.JOUR, cfg.PARTITION]]
    precedent = reperes.shift()
    frontiere = reperes.ne(precedent).fillna(True).any(axis=1)
    secondes = donnees[cfg.HORODATAGE].diff().dt.total_seconds()
    return (frontiere | secondes.isna() | secondes.le(0)
            | secondes.gt(cfg.PAS_NOMINAL_S + cfg.TOLERANCE_PAS_S)).astype("int64").cumsum()


def comparer_detecteurs(train, segments):
    """Ajuster les détecteurs globaux sur Train et le glissant par segment."""
    valeurs = marquer_invalides(train)
    local = valeurs.groupby(segments, sort=False).transform(
        lambda x: hampel_glissant(x, fenetre=cfg.FENETRE_HAMPEL, k=cfg.SEUIL_HAMPEL_GLISSANT)
    )
    return dict(zip(DETECTEURS, (
        valeurs.apply(regle_3sigma, k=cfg.SEUIL_GLOBAL),
        valeurs.apply(hampel, k=cfg.SEUIL_GLOBAL),
        local,
    ), strict=True))


def reparer(df, longueur_max=3):
    """Interpoler seulement les trous entièrement entourés dans ce segment."""
    sortie = df.copy()
    for col in sortie:
        manque = sortie[col].isna()
        blocs = manque.ne(manque.shift()).cumsum()
        taille = manque.groupby(blocs).transform("sum")
        interpoler = manque & taille.le(longueur_max)
        sortie.loc[interpoler, col] = sortie[col].interpolate(limit_area="inside")[interpoler]
    return sortie


def nettoyer(df, segments, colonnes_protegees=(cfg.CIBLE,)):
    """Corriger les invalidités objectives et réparer les entrées par segment.

    Les détecteurs constituent un diagnostic. Le CO mesuré est préservé.
    """
    marque = marquer_invalides(df)
    colonnes = marque.columns.difference(colonnes_protegees, sort=False)
    sortie = marque.copy()
    protegees = df.columns.intersection(colonnes_protegees)
    for col in protegees:
        sortie[col] = df[col]
    for _, bloc in marque.groupby(segments, sort=False):
        repare = reparer(bloc[colonnes], longueur_max=cfg.TROU_MAX)
        for col in colonnes:
            sortie.loc[bloc.index, col] = repare[col]
    retires = df.notna() & marque.isna()
    for col in protegees:
        retires[col] = False
    bilan = pd.DataFrame({
        "Supprimées": retires.sum(),
        "Réparées": (sortie.notna() & (df.isna() | retires)
                     & ~sortie.columns.isin(colonnes_protegees)).sum(),
        "NaN restants": sortie.isna().sum(),
    })
    return sortie, bilan
