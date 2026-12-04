"""Régresseurs d'entrée et alignement, d'après le chapitre 6 du tutoriel."""

from numbers import Integral

import pandas as pd

import config as cfg


def construire_regresseurs(X, retards, segments):
    """Construire X(k-d) exclusivement à l'intérieur de chaque segment continu."""
    if not X.index.equals(segments.index) or segments.isna().any():
        raise ValueError("Chaque ligne doit avoir un segment, dans le même ordre que X.")
    if cfg.CIBLE in X.columns:
        raise ValueError("Le CO mesuré est réservé à la cible.")
    blocs = X.groupby(segments, sort=False)
    colonnes = {}
    for colonne, liste in retards.items():
        for retard in liste:
            if not isinstance(retard, Integral) or retard < 0:
                raise ValueError(f"Retard invalide pour {colonne} : {retard}")
            colonnes[f"{colonne}(k-{retard})"] = blocs[colonne].shift(retard)
    return pd.DataFrame(colonnes, index=X.index)


def aligner(R, cible):
    """Aligner la cible par index et garder uniquement les lignes complètes."""
    y = cible.reindex(R.index)
    valide = R.notna().all(axis=1) & y.notna()
    return R.loc[valide], y.loc[valide]


def decouper_chrono(index, partitions):
    """Conserver les étiquettes du classeur sur les lignes alignées, sans mélange."""
    etiquette = partitions.reindex(index)
    if not etiquette.isin(cfg.PARTITIONS).all():
        raise ValueError("Partition absente ou inconnue pour une ligne alignée.")
    ordre = etiquette.map(dict(zip(cfg.PARTITIONS, range(len(cfg.PARTITIONS)), strict=True)))
    if not ordre.is_monotonic_increasing:
        raise ValueError("Les partitions doivent se succéder dans l'ordre chronologique.")
    return {nom: etiquette.index[etiquette.eq(nom)] for nom in cfg.PARTITIONS}


def correlations(R, y):
    """Classer les régresseurs selon la valeur absolue de Pearson."""
    return R.corrwith(y).abs().sort_values(ascending=False, kind="stable")


def correlation_croisee(u, y, segments, d_max=15):
    """Pearson signé entre u(k-d) et y(k) pour chaque retard de 0 à d_max."""
    if not isinstance(d_max, Integral) or d_max < 0:
        raise ValueError("Le retard maximal doit être un entier positif ou nul.")
    retards = range(d_max + 1)
    R = construire_regresseurs(u.to_frame(), {u.name: retards}, segments)
    return R.corrwith(y).set_axis(pd.Index(retards, name="Retard (échantillons)"))
