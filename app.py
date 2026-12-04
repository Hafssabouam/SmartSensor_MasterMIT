"""Entrée unique de SmartSensor."""
from functools import lru_cache
import logging

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from plotly.offline import get_plotlyjs
from pydantic import BaseModel, FiniteFloat

from services.catalog import ROOT, PROJECTS, artifacts, comparison, dataset, profile, project_dir, read_table, records
from services.inference import choices, predict, sample, schema
from services.replay import SCENARIOS, SOURCES, series

app = FastAPI(title="SmartSensor – Intelligent Soft Sensing Platform")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")
PAGES = {"dashboard": "Vue d’ensemble", "dataset": "Données", "prediction": "Prédiction",
         "comparison": "Comparaison", "supervision": "Supervision", "steps": "Étapes scientifiques",
         "reports": "Rapports"}
STEPS = ["Exploration des données", "Prétraitement", "Construction des régresseurs", "Régression linéaire",
         "Modélisation non linéaire", "Validation", "Supervision", "Robustesse et synthèse"]


def check(key):
    if key not in PROJECTS:
        raise HTTPException(404, "Projet inconnu.")


def model_check(key, model):
    check(key)
    if model not in choices(key):
        raise HTTPException(404, "Modèle entraîné indisponible.")


def calculate(operation, *args):
    try:
        return operation(*args)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, ImportError, AttributeError) as error:
        logging.exception("Impossible de charger un livrable scientifique.")
        raise HTTPException(503, "Livrable scientifique indisponible dans cet environnement.") from error


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"projects": PROJECTS, "pages": PAGES})


@app.get("/projects/{key}")
@app.get("/projects/{key}/{page}")
def project(request: Request, key: str, page: str = "dashboard"):
    check(key)
    if page not in PAGES:
        raise HTTPException(404)
    return templates.TemplateResponse(request, f"{page}.html", dict(
        projects=PROJECTS, pages=PAGES, key=key, page=page, project=PROJECTS[key], steps=STEPS))


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(ROOT / "static" / "favicon.ico", media_type="image/vnd.microsoft.icon")


@app.get("/assets/plotly.js", include_in_schema=False)
@lru_cache(maxsize=1)
def plotly():
    return Response(get_plotlyjs(), media_type="application/javascript", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/projects")
def catalog():
    return {key: dict(count=len(dataset(key)), models=len(choices(key)), targets=len(meta["targets"]))
            for key, meta in PROJECTS.items()}


@app.get("/api/{key}/profile")
def data_profile(key: str):
    check(key)
    return profile(key)


@app.get("/api/{key}/data")
def data(key: str, offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100),
         order: str | None = None, descending: bool = False, search: str = Query("", max_length=100)):
    check(key)
    frame = dataset(key)
    if search:
        mask = frame.astype(str).apply(lambda col: col.str.contains(search, case=False, regex=False)).any(axis=1)
        frame = frame.loc[mask]
    if order in frame:
        frame = frame.sort_values(order, ascending=not descending, kind="stable")
    return {"total": len(frame), "rows": records(frame.iloc[offset:offset + limit])}


@app.get("/api/{key}/variable")
def variable(key: str, column: str):
    check(key)
    if column not in profile(key)["numeric"]:
        raise HTTPException(404, "Variable numérique inconnue.")
    frame = dataset(key)
    meta = PROJECTS[key]
    values = frame[column].where(frame[column].ne(meta["sentinel"]))
    x = frame[meta["time"]] if meta["time"] else frame.index
    return records(values.to_frame("value").assign(position=x))


@app.get("/api/{key}/models")
def models(key: str):
    check(key)
    return choices(key)


@app.get("/api/{key}/model")
def model_description(key: str, model: str):
    model_check(key, model)
    return calculate(schema, key, model)


@app.get("/api/{key}/sample")
def model_sample(key: str, model: str, index: int | None = Query(None, ge=0)):
    model_check(key, model)
    return calculate(sample, key, model, index)


class Prediction(BaseModel):
    model: str
    values: dict[str, FiniteFloat]


@app.post("/api/{key}/predict")
def inference(key: str, payload: Prediction):
    model_check(key, payload.model)
    return calculate(predict, key, payload.model, payload.values)


@app.get("/api/{key}/comparison")
def metrics(key: str):
    check(key)
    return comparison(key)


@app.get("/api/{key}/series")
def traces(key: str, target: str | None = None, replay: bool = False, scenario: str = "historique"):
    check(key)
    if target is None:
        return {"targets": list(SOURCES[key]), "scenarios": SCENARIOS if key != "master_mit" else ["historique"]}
    if target not in SOURCES[key] or scenario not in SCENARIOS or (key == "master_mit" and scenario != "historique"):
        raise HTTPException(404, "Série ou scénario indisponible.")
    return calculate(series, key, target, replay, scenario)


@app.get("/api/{key}/artifacts")
def files(key: str):
    check(key)
    return artifacts(key)


@app.get("/files/{key}/{path:path}")
def artifact(key: str, path: str, download: bool = False, preview: bool = False):
    check(key)
    if path not in artifacts(key):
        raise HTTPException(404, "Fichier indisponible.")
    root = project_dir(key).resolve()
    file = (root / path).resolve()
    if not file.is_relative_to(root):
        raise HTTPException(404)
    if preview and file.suffix == ".csv":
        return records(read_table(file).head(50))
    if preview and file.suffix in {".md", ".json", ".txt"} and file.stat().st_size < 150_000:
        return Response(file.read_text(encoding="utf-8-sig"), media_type="text/plain")
    return FileResponse(file, filename=file.name if download else None)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
