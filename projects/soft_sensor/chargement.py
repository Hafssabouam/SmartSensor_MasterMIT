"""Lecture du classeur source et diagnostics sans modification des observations."""

import numpy as np
import pandas as pd

import config as cfg


def charger_donnees():
    """Lire la feuille de mesures en conservant les identifiants d'expérience."""
    donnees = pd.read_excel(
        cfg.CLASSEUR,
        sheet_name=cfg.FEUILLE_DONNEES,
        engine="openpyxl",
        dtype={cfg.JOUR: "string", cfg.PARTITION: "string"},
        keep_default_na=False,
        na_values=[""],
    )
    manquantes = set(cfg.COLONNES_ATTENDUES).difference(donnees.columns)
    if manquantes:
        raise ValueError(f"Colonnes absentes de la feuille : {sorted(manquantes)}")
    return donnees


def audit_colonnes(donnees):
    """Compter les valeurs suspectes par colonne à partir de conversions locales."""
    audit = donnees.isna().sum().to_frame("manquantes")
    numeriques = donnees.loc[:, cfg.COLONNES_NUMERIQUES]
    valeurs = numeriques.apply(pd.to_numeric, errors="coerce")
    audit["non_numeriques"] = (numeriques.notna() & valeurs.isna()).sum()
    audit["infinies"] = np.isinf(valeurs).sum()
    audit["sentinelle_-9999"] = valeurs.eq(cfg.SENTINELLE_TUTORIEL).sum()
    audit["negatives_hors_sentinelle"] = (
        np.isfinite(valeurs) & valeurs.lt(0) & valeurs.ne(cfg.SENTINELLE_TUTORIEL)
    ).sum()
    return audit.astype("Int64")


def audit_temps(donnees):
    """Mesurer les écarts consécutifs dans l'ordre du fichier, en secondes."""
    dates = pd.to_datetime(donnees[cfg.HORODATAGE], errors="coerce")
    jours = donnees[cfg.JOUR]
    meme_jour = jours.eq(jours.shift()).fillna(False)
    changement = jours.notna() & jours.shift().notna() & ~meme_jour
    ecarts = dates.diff().dt.total_seconds()
    internes = ecarts[meme_jour]
    positifs = internes[internes.gt(0)]
    return {
        "horodatages_invalides": int((donnees[cfg.HORODATAGE].notna() & dates.isna()).sum()),
        "horodatages_non_croissants": int(ecarts.le(0).sum()),
        "horodatages_dupliques": int(dates.dropna().duplicated().sum()),
        "jours_invalides": int((jours.notna() & ~jours.str.fullmatch(r"[0-9]{8}")).sum()),
        "changements_experience": int(changement.sum()),
        "ecarts_entre_experiences": ecarts[changement],
        "ecarts_internes": positifs,
        "ecarts_courts": positifs[positifs.lt(cfg.PAS_NOMINAL_S - cfg.TOLERANCE_PAS_S)],
        "ruptures_internes": positifs[positifs.gt(cfg.PAS_NOMINAL_S + cfg.TOLERANCE_PAS_S)],
        "temps_experience_non_croissant": int(
            pd.to_numeric(donnees[cfg.TEMPS_EXPERIENCE], errors="coerce")
            .diff()[meme_jour].le(0).sum()
        ),
    }


def resume_partitions(donnees):
    """Décrire les blocs fournis dans leur ordre d'apparition."""
    groupes = donnees.groupby(cfg.PARTITION, sort=False, dropna=False)
    resume = groupes.agg(
        lignes=(cfg.HORODATAGE, "size"),
        debut=(cfg.HORODATAGE, "first"),
        fin=(cfg.HORODATAGE, "last"),
        jours=(cfg.JOUR, "nunique"),
    )
    resume["part (%)"] = 100 * resume["lignes"] / len(donnees)
    return resume
