
from pathlib import Path

# ============================================================
# CHEMINS DU PROJET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = BASE_DIR / "resultats"
FIGURES_DIR = RESULTS_DIR / "figures"


# ============================================================
# DATASETS DISPONIBLES
# ============================================================

DATASETS = {
    "personne1": RAW_DIR / "AirQualityUCI.csv",
    "personne2": RAW_DIR / "Hiba_Temperature_Modulation_Simplifie.csv",
    "personne3": RAW_DIR / "undermodilation.csv",
}


# ============================================================
# DATASET ACTIF : PERSONNE 3
# ============================================================

DATASET_ACTIF = "personne3"
DATASET = DATASETS[DATASET_ACTIF]


# ============================================================
# VARIABLES DU DATASET
# ============================================================

CAPTEURS = [f"S{i}_max" for i in range(1, 17)]

CIBLES = ["ace_conc", "eth_conc"]

META = ["exp", "batch", "gas", "lab", "col"]


# ============================================================
# CONFIGURATION GENERALE
# ============================================================

RANDOM_STATE = 42

METRIQUES = ["MAE", "RMSE", "R2"]


# ============================================================
# DECOUPAGE CHRONOLOGIQUE
# ============================================================

# Les sessions restent entières.
# L'ordre respecte la chronologie des expériences.

BLOCS = {
    "apprentissage": [
        "day-1-morning",
        "day-2-morning",
    ],

    "validation": [
        "day-2-afternoon",
    ],

    "controle": [
        "day-3-morning",
        "day-4-afternoon",
    ],
}


# ============================================================
# MODELES
# ============================================================

REFERENCE = "Linear Regression"

NEURONES = [
    (4,),
    (8,),
    (16,),
    (32, 16),
]


# ============================================================
# CRITERES D'ACCEPTATION
# ============================================================

CRITERES = {
    "ace_conc": {
        "R_min": 0.90,
        "RMSE_max": 0.10,
        "gain_min": 1.05,
        "biais_max": 0.20,
    },

    "eth_conc": {
        "R_min": 0.90,
        "RMSE_max": 0.10,
        "gain_min": 1.05,
        "biais_max": 0.20,
    },
}


# ============================================================
# VERIFICATION DES DOSSIERS
# ============================================================

def creer_dossiers():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
