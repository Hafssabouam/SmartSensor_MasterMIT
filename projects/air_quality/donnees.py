"""Chargement des données réelles (remplace le simulateur du tutoriel).

Le tutoriel fournit un simulateur (simulateurs.py) qui livre aussi la « vérité terrain ». Ici les
données sont réelles : il n'existe ni y_vrai, ni X_propre, ni masques. On expose donc seulement
ce qu'une vraie station fournirait : X (entrées brutes), y_mesure (analyseur de référence brut),
la période d'échantillonnage et les métadonnées. Le code d'erreur de l'acquisition est -200.
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DOSSIER_DONNEES = Path(__file__).parent / "donnees"


@dataclass
class DonneesProcede:
    titre: str
    X: pd.DataFrame          # entrées brutes (avec des -200)
    y_mesure: pd.DataFrame   # sorties de l'analyseur, brutes (avec des -200), une colonne par gaz
    Ts_min: float            # période d'échantillonnage en minutes
    meta: dict               # unités
    temps: pd.Series         # horodatage (figures et rapport)


def charger(fichier: str, entrees: list, gaz: dict, Ts_min: float) -> DonneesProcede:
    """Lit le fichier AirQuality d'origine, sans modifier aucune valeur (les -200 sont conservés)."""
    df = pd.read_csv(DOSSIER_DONNEES / fichier, sep=";", decimal=",")
    df = df.dropna(axis=1, how="all").dropna(how="all")       # colonnes et lignes vides de fin de fichier
    temps = pd.to_datetime(df["Date"] + " " + df["Time"].str.replace(".", ":", regex=False),
                           format="%d/%m/%Y %H:%M:%S").reset_index(drop=True)
    sorties = [g["colonne"] for g in gaz.values()]
    return DonneesProcede(
        titre="Qualité de l'air (CO, C6H6, NOx, NO2)",
        X=df[entrees].astype(float).reset_index(drop=True),
        y_mesure=df[sorties].astype(float).reset_index(drop=True),
        Ts_min=Ts_min,
        meta={"unites": {g["colonne"]: g["unite"] for g in gaz.values()}},
        temps=temps,
    )
