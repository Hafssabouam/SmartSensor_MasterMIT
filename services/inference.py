"""Inférence avec les modèles et régresseurs sauvegardés."""
from functools import lru_cache
from importlib import import_module
from threading import Lock
import sys

import joblib
import numpy as np
import pandas as pd

from .catalog import CAMPAIGN, PROJECTS, air, dataset, project_dir, soft

LOAD_LOCK = Lock()


def load_model(key, path):
    module = import_module(f"projects.{key}.modeles")
    with LOAD_LOCK:
        previous = sys.modules.get("modeles")
        sys.modules["modeles"] = module
        try:
            return joblib.load(path)
        finally:
            if previous is None:
                sys.modules.pop("modeles", None)
            else:
                sys.modules["modeles"] = previous


def choices(key):
    names = {"lineaire": "Linéaire", "mlp": "MLP"}
    if key == "master_mit":
        return {}
    if key == "air_quality":
        return {f"{gas}/{kind}": f"{gas} · {label}" for gas in air.GAZ
                for kind, label in {**names, "retenu": "Modèle retenu"}.items()}
    return names


@lru_cache(maxsize=16)
def bundle(key, name):
    project = PROJECTS[key]
    target, unit = next(iter(project["targets"].items()))
    columns = project["inputs"]
    clip = None
    if key == "methane":
        path = {"lineaire": "etape4/lineaire.joblib", "mlp": "etape5/mlp.joblib"}[name]
        model = load_model(key, project_dir(key) / "resultats" / path)
    else:
        columns = [f"{column}(k-0)" for column in columns]
        if key == "soft_sensor":
            if name == "mlp":
                artifact = load_model(key, soft.DOSSIER_ETAPE5 / "modele_mlp.joblib")
                model, saved = artifact["modele"], artifact["regresseurs"]
            else:
                model = import_module("projects.soft_sensor.modeles").Lineaire()
                with np.load(soft.DOSSIER_ETAPE4 / "modele_lineaire.npz", allow_pickle=False) as archive:
                    model.coef, saved = archive["coef"], list(archive["regresseurs"])
            if list(saved) != columns:
                raise ValueError("Ordre des régresseurs incompatible.")
        else:
            gas, kind = name.split("/")
            target, unit = air.GAZ[gas]["colonne"], air.GAZ[gas]["unite"]
            suffix = "" if kind == "retenu" else f"_{kind}"
            artifact = load_model(key, project_dir(key) / CAMPAIGN / "modeles" / f"{gas}{suffix}.joblib")
            clip = 0
            if isinstance(artifact, dict):
                model, columns, clip = artifact["model"], artifact["columns"], artifact["clip_min"]
            else:
                model = artifact
    return model, columns, target, unit, clip


def sample(key, name, index):
    _, columns, target, _, _ = bundle(key, name)
    project = PROJECTS[key]
    frame = dataset(key)
    raw = frame[project["inputs"]].apply(pd.to_numeric, errors="coerce")
    if project["sentinel"] is not None:
        raw = raw.replace(project["sentinel"], np.nan)
    valid = raw.index[np.isfinite(raw).all(axis=1)]
    index = int(valid[0]) if index is None else index
    if index not in valid:
        raise ValueError("Cet indice ne correspond pas à un échantillon aux entrées valides.")
    values = {}
    for column in columns:
        if "(k-" not in column:
            values[column] = float(raw.at[index, column])
            continue
        base, lag = column.split("(k-")
        lag = int(lag.rstrip(")"))
        value = raw.at[index, base]
        if lag and index >= lag:
            delta = frame.at[index, project["time"]] - frame.at[index - lag, project["time"]]
            earlier = raw.at[index - lag, base]
            if delta == pd.Timedelta(hours=lag) and np.isfinite(earlier):
                value = earlier
        values[column] = float(value)
    measured = pd.to_numeric(frame.at[index, target], errors="coerce")
    measured = float(measured) if np.isfinite(measured) and measured != project["sentinel"] else None
    return {"index": index, "values": values, "measured": measured}


def schema(key, name):
    model, columns, target, unit, clip = bundle(key, name)
    network = getattr(model, "reseau", getattr(model, "net", model))
    layers = getattr(network, "hidden_layer_sizes", ())
    return {"type": type(model).__name__, "layers": [len(columns), *layers, 1] if layers else None,
            "activation": getattr(network, "activation", None),
            "parameters": sum(a.size for a in [*network.coefs_, *network.intercepts_]) if layers else None,
            "transforms": [label for label, _ in getattr(model, "steps", [])] or
            (["StandardScaler X et y"] if hasattr(model, "sx") else []),
            "clip_min": clip, "target": target, "unit": unit, "columns": columns}


def predict(key, name, values):
    model, columns, target, unit, clip = bundle(key, name)
    if set(values) != set(columns):
        raise ValueError("Renseignez exactement les variables du modèle.")
    matrix = np.array([[values[column] for column in columns]], dtype=float)
    if not np.isfinite(matrix).all() or (matrix == PROJECTS[key]["sentinel"]).any():
        raise ValueError("Les valeurs doivent être finies et différentes du code de mesure invalide.")
    if key == "methane" and values["PD"] not in (0, 1):
        raise ValueError("PD doit valoir 0 ou 1.")
    features = pd.DataFrame(matrix, columns=columns) if key != "methane" else matrix
    value = float(np.ravel(model.predict(features))[0])
    if not np.isfinite(value):
        raise ValueError("Le modèle n’a pas retourné une estimation finie.")
    return {"estimate": max(clip, value) if clip is not None else value, "target": target, "unit": unit,
            "model": choices(key)[name], "inputs": values}
