"""Rejeu des traces et scénarios explicitement étiquetés."""
import json

import numpy as np
import pandas as pd

from projects.air_quality import supervision as air_supervision
from projects.methane import supervision as methane_supervision
from projects.soft_sensor import supervision as soft_supervision

from .catalog import CAMPAIGN, air, project_dir, read_table, records

SOURCES = {
    "soft_sensor": {"CO": "resultats/etape6/predictions_residus.csv"},
    "methane": {"CH₄": "resultats/etape6/predictions.csv"},
    "air_quality": {gas: f"{CAMPAIGN}/predictions_{gas}.csv" for gas in air.GAZ},
    "master_mit": {gas: f"resultats/supervision_{gas}.csv" for gas in ("ace_conc", "eth_conc")},
}
SCENARIOS = ["historique", "bruit", "biais", "derive", "gel", "maintenance"]


def series(key, target, supervision=False, scenario="historique"):
    root = project_dir(key)
    source = SOURCES[key][target]
    frame = read_table(root / source)
    if key == "soft_sensor":
        columns = ["Date_heure", "Mesuré", "MLP", "Linéaire"]
    elif key == "methane":
        columns = ["index", "cible", "mlp", "lineaire", "persistance"]
    elif key == "air_quality":
        columns = ["date", "mesure", "retenu", "lineaire", "mlp"]
    else:
        columns = ["Experiment", "Valeur_analyseur", "Valeur_soft_sensor", "Valeur_publiee"]
        if not supervision:
            source = "resultats/predictions_oof.csv"
            frame = read_table(root / source)
            frame = frame[frame["Cible"].eq(target)]
            frame = frame.pivot(index="Experiment", columns="Modele", values="Prediction").join(
                frame.groupby("Experiment")["Valeur_reelle"].first()).reset_index()
            columns = ["Experiment", "Valeur_reelle", *[c for c in frame if c not in ("Experiment", "Valeur_reelle")]]
    if not supervision:
        data = frame[columns].rename(columns={columns[0]: "position", columns[1]: "mesure"})
        return dict(source=source, rows=records(data))
    data = frame[columns[:3]].set_axis(["position", "mesure", "estimation"], axis=1).copy()
    archive_names = {"biais": "biais", "derive": "dérive", "gel": "gel", "maintenance": "maintenance"}
    if key == "soft_sensor" and scenario != "bruit":
        filename = "rejeu" if scenario == "historique" else archive_names[scenario]
        source = f"resultats/etape7/{filename}.csv"
        frame = read_table(root / source)
        data = frame[["Date_heure", "CO original", "Estimation brute", "Analyseur", "CUSUM+", "CUSUM−", "Alarme"]]
        data = data.set_axis(["position", "mesure", "estimation", "analyseur", "cusum_plus", "cusum_moins", "alarme"], axis=1)
    elif key == "methane" and scenario != "bruit":
        source = f"resultats/etape7/{'normal' if scenario == 'historique' else scenario}.csv"
        trace = read_table(root / source)
        data = data.assign(analyseur=trace["reference"], cusum=trace["cusum"], alarme=trace["alarme"])
    elif key == "master_mit":
        data = data.assign(analyseur=data["mesure"], cusum_plus=frame["CUSUM_plus"],
                           cusum_moins=frame["CUSUM_moins"], mode=frame["Mode"])
    else:
        if key == "air_quality":
            metadata = json.loads((root / CAMPAIGN / "metriques.json").read_text(encoding="utf-8"))
            metadata = metadata["supervision"][target]
            starts = pd.to_datetime(data["position"]).diff().ne(pd.Timedelta(hours=1)).cumsum()
            segments = list(starts.groupby(starts, sort=False).groups.values())
            data = data.loc[max(segments, key=len)].reset_index(drop=True)
            calibration = metadata["parametres"]
        else:
            calibration = json.loads((root / "resultats/etape7/calibration.json").read_text(encoding="utf-8"))
        measure = data["mesure"].to_numpy(float)
        start = len(measure) // 4
        observed = measure.copy()
        if scenario == "bruit":
            observed[start:] += np.random.default_rng(42).normal(0, calibration["sigma"], len(measure) - start)
        elif scenario != "historique":
            observed = air_supervision.injecter_defaut(measure, scenario, start, len(measure) - start, 6 * calibration["sigma"])
        data["analyseur"] = observed
        zmax = calibration.get("z_max", 3)
        z = np.clip((observed - data["estimation"] - calibration["mu"]) / calibration["sigma"], -zmax, zmax)
        k, h = calibration["k"], calibration["h"]
        if key == "methane":
            data["cusum"] = methane_supervision.cusum(z, k)
            data["alarme"] = data["cusum"].gt(h) | data["analyseur"].isna()
        else:
            if key == "soft_sensor":
                plus, minus, _ = soft_supervision.cusum(z, frame["Segment"], k, h)
            else:
                _, plus, minus = air_supervision.cusum(z, k, h)
            data["cusum_plus"], data["cusum_moins"] = plus, minus
            data["alarme"] = np.maximum(plus, minus) > h
            if key == "air_quality":
                decision = air_supervision.superviser(observed, data["estimation"].to_numpy(), calibration)
                data["mode"] = decision["source"]
                if decision["alarme"] is not None:
                    data.loc[decision["alarme"], "alarme"] = True
    data["residu"] = data["analyseur"] - data["estimation"]
    return dict(source=source, scenario=scenario, rows=records(data))

