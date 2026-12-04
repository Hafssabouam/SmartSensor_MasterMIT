"""Lecture des livrables officiels et prédictions de l'interface."""

from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import config as cfg
from modeles import Lineaire

RESULTATS = cfg.RACINE / "resultats"
ENTREES = list(cfg.ENTREES_PRINCIPALES)
UNITES = {
    **dict.fromkeys(ENTREES, "MΩ (MOhm dans Excel)"),
    cfg.CIBLE: "ppm", cfg.TEMPS_EXPERIENCE: "s",
    **dict(zip(cfg.ENTREES_COMPLEMENTAIRES, ("% HR", "°C", "mL/min", "V"), strict=True)),
}


@st.cache_data
def csv(etape, nom):
    return pd.read_csv(RESULTATS / f"etape{etape}" / nom, sep=";", na_values=["Non calculable"])


@st.cache_data
def fichier_json(etape, nom):
    return json.loads((RESULTATS / f"etape{etape}" / nom).read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Lecture du classeur…")
def lire_excel(contenu=None):
    """Utiliser la feuille officielle si présente, sinon la première feuille."""
    source = cfg.CLASSEUR if contenu is None else BytesIO(contenu)
    with pd.ExcelFile(source, engine="openpyxl") as classeur:
        feuille = cfg.FEUILLE_DONNEES if cfg.FEUILLE_DONNEES in classeur.sheet_names else classeur.sheet_names[0]
        table = classeur.parse(feuille, keep_default_na=False, na_values=[""])
    return table, feuille


def audit(table, attendues):
    lignes = []
    for col in attendues:
        presente = col in table
        numerique = pd.to_numeric(table[col], errors="coerce") if presente and col in UNITES else None
        invalides = None if numerique is None else int(
            (table[col].notna() & (~np.isfinite(numerique) | numerique.eq(cfg.SENTINELLE_TUTORIEL))).sum()
        )
        lignes.append({
            "Colonne attendue": col, "Unité déclarée": UNITES.get(col, "—"),
            "En-tête conforme": "Oui" if presente else "Absent",
            "Cellules manquantes": int(table[col].isna().sum()) if presente else None,
            "Valeurs invalides": invalides,
        })
    return pd.DataFrame(lignes)


@st.cache_resource
def modeles():
    mlp = joblib.load(cfg.DOSSIER_ETAPE5 / "modele_mlp.joblib")
    ordre = [f"{col}(k-0)" for col in ENTREES]
    lineaire = Lineaire()
    with np.load(cfg.DOSSIER_ETAPE4 / "modele_lineaire.npz", allow_pickle=False) as archive:
        if list(archive["regresseurs"]) != ordre or mlp["regresseurs"] != ordre:
            raise ValueError("Ordre des régresseurs différent de celui des modèles officiels.")
        lineaire.coef = archive["coef"]
    return lineaire, mlp["modele"], ordre


@st.cache_data
def references_train():
    table, _ = lire_excel()
    train = table.loc[table[cfg.PARTITION].eq("Train"), ENTREES]
    bornes = train.agg(["min", "max"])
    exemples = train.iloc[np.linspace(0, len(train) - 1, 5, dtype=int)].reset_index()
    return bornes, exemples


def predire(table):
    absentes = [col for col in ENTREES if col not in table]
    if absentes:
        raise ValueError("En-têtes manquants : " + ", ".join(absentes))
    X = table.loc[:, ENTREES].apply(pd.to_numeric, errors="coerce")
    finies = (np.isfinite(X) & X.ne(cfg.SENTINELLE_TUTORIEL)).all(axis=1)
    bornes, _ = references_train()
    hors_domaine = (
        X.lt(bornes.loc["min"]) | X.gt(bornes.loc["max"])
    )
    lineaire, mlp, ordre = modeles()
    sortie = pd.DataFrame(index=X.index)
    sortie["Linéaire (ppm)"] = np.nan
    sortie["MLP (ppm)"] = np.nan
    if finies.any():
        matrice = X.loc[finies].set_axis(ordre, axis=1)
        sortie.loc[finies, "Linéaire (ppm)"] = lineaire.predict(matrice)
        sortie.loc[finies, "MLP (ppm)"] = mlp.predict(matrice)
    resultat_fini = np.isfinite(sortie).all(axis=1)
    sortie["Entrées hors domaine"] = [
        ", ".join(nom.split()[0] for nom in ENTREES if ligne[nom]) if ok else ""
        for ok, (_, ligne) in zip(finies, hors_domaine.iterrows(), strict=True)
    ]
    sortie["Estimation négative"] = sortie[["Linéaire (ppm)", "MLP (ppm)"]].lt(0).any(axis=1)
    sortie["État"] = np.select(
        [~finies, ~resultat_fini, hors_domaine.any(axis=1)],
        ["Entrées invalides", "Estimation invalide", "Hors domaine Train"],
        default="Dans le domaine Train",
    )
    return sortie


def fichiers_resultats(suffixes):
    return sorted(path for path in RESULTATS.glob("etape*/*") if path.suffix.lower() in suffixes)
