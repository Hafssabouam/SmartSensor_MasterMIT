"""Données et livrables scientifiques conservés dans les quatre projets."""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import pandas as pd

from projects.air_quality import config as air
from projects.master_mit import config as mit
from projects.methane import config as methane
from projects.soft_sensor import config as soft

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "resultats/qualite_air_graine_2024101"

PROJECTS = {
    "soft_sensor": dict(title="CO · Modulation thermique", icon="◉", description="Estimation du monoxyde de carbone par quatorze capteurs résistifs.", inputs=list(soft.ENTREES_PRINCIPALES), targets={soft.CIBLE: "ppm"}, time=soft.HORODATAGE, sentinel=-9999),
    "methane": dict(title="Méthane · Prévision", icon="◇", description="Prévision de la concentration de méthane à six lignes d’horizon.", inputs=methane.FEATURES, targets={methane.TARGET: "% CH₄"}, time=None, sentinel=None),
    "air_quality": dict(title="Qualité de l’air", icon="≋", description="Estimation de quatre polluants sur les mesures horaires AirQuality UCI.", inputs=air.ENTREES, targets={v["colonne"]: v["unite"] for v in air.GAZ.values()}, time="Horodatage", sentinel=-200),
    "master_mit": dict(title="Master MIT · Mélanges gazeux", icon="▦", description="Estimation d’acétone et d’éthanol par capteurs modulés et validation par sessions.", inputs=mit.CAPTEURS, targets=dict.fromkeys(mit.CIBLES, "unité non documentée"), time=None, sentinel=None),
}


def project_dir(key):
    return ROOT / "projects" / key


@lru_cache(maxsize=4)
def dataset(key):
    if key == "soft_sensor":
        frame = pd.read_excel(soft.CLASSEUR, sheet_name=soft.FEUILLE_DONNEES)
    elif key == "methane":
        source = project_dir(key) / "Methane_Dataset.txt"
        with source.open(encoding="utf-8") as stream:
            skip = next(i + 1 for i, line in enumerate(stream) if line.strip().lower() == "@data")
        frame = pd.read_csv(source, skiprows=skip, header=None, names=[*methane.FEATURES, methane.TARGET])
    elif key == "air_quality":
        frame = pd.read_csv(project_dir(key) / "donnees" / air.FICHIER, sep=";", decimal=",")
        frame = frame.dropna(axis=1, how="all").dropna(how="all").copy()
        frame["Horodatage"] = pd.to_datetime(frame["Date"] + " " + frame["Time"], format="%d/%m/%Y %H.%M.%S")
    else:
        frame = pd.read_csv(mit.DATASET)
    return frame.reset_index(drop=True)


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15))


@lru_cache(maxsize=4)
def profile(key):
    frame = dataset(key)
    project = PROJECTS[key]
    numeric = frame[[*project["inputs"], *project["targets"]]].apply(pd.to_numeric, errors="coerce")
    sentinel = numeric.eq(project["sentinel"]) if project["sentinel"] is not None else numeric.isna() & False
    clean = numeric.mask(sentinel)
    parts = {}
    if key == "soft_sensor":
        parts = frame[soft.PARTITION].value_counts().to_dict()
    elif key == "methane":
        parts = dict(read_table(project_dir(key) / "resultats/etape3/partitions.csv").itertuples(index=False, name=None))
    elif key == "air_quality":
        details = json.loads((project_dir(key) / CAMPAIGN / "metriques.json").read_text(encoding="utf-8"))["details"]
        parts = {gas: detail["observations"] for gas, detail in details.items()}
    else:
        parts = {block: int(frame["batch"].isin(batches).sum()) for block, batches in mit.BLOCS.items()}
    return dict(count=len(frame), columns=list(frame), numeric=list(clean), missing=frame.isna().sum().to_dict(),
                invalid=sentinel.sum().to_dict(), stats=records(clean.describe().T.rename_axis("variable").reset_index()),
                correlation=records(clean.corr()), partitions=parts)


def read_table(path):
    with path.open(encoding="utf-8-sig") as stream:
        header = stream.readline()
    return pd.read_csv(path, sep=";" if header.count(";") > header.count(",") else ",")


def artifacts(key):
    root = project_dir(key)
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*")
                  if path.is_file() and path.suffix.lower() in {".csv", ".png", ".md", ".pdf", ".json", ".txt", ".xlsx"}
                  and not path.name.startswith(".") and path.name != "requirements.txt")


def comparison(key):
    base = project_dir(key)
    if key == "air_quality":
        details = json.loads((base / CAMPAIGN / "metriques.json").read_text(encoding="utf-8"))["details"]
        return {gas: [dict(Modèle=label, **detail[field]) for label, field in
                      [("Linéaire", "lineaire"), ("MLP", "mlp"), (detail["retenu"], "modele_retenu")]]
                for gas, detail in details.items()}
    paths = {"methane": "resultats/etape6/metriques.csv", "soft_sensor": "resultats/etape6/metriques.csv",
             "master_mit": "resultats/performances_globales.csv"}
    table = read_table(base / paths[key]).rename(columns={"Unnamed: 0": "Modèle"})
    if key == "master_mit":
        return {target: records(part) for target, part in table.groupby("Cible")}
    return {next(iter(PROJECTS[key]["targets"])): records(table)}
