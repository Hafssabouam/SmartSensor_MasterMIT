from pathlib import Path

# ============================================================
# CHEMINS DU PROJET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = BASE_DIR / "resultats"


# ============================================================
# DATASETS DISPONIBLES
# ============================================================

DATASETS = {
    "personne1": RAW_DIR / "AirQualityUCI.csv",
    "personne2": RAW_DIR / "Hiba_Temperature_Modulation_Simplifie.csv",
    "personne3": RAW_DIR / "undermodilation.csv",
}


# ============================================================
# CONFIGURATION GENERALE
# ============================================================

RANDOM_STATE = 42

TRAIN_RATIO = 0.60
VALIDATION_RATIO = 0.20
CONTROL_RATIO = 0.20


# ============================================================
# VERIFICATION DES DOSSIERS
# ============================================================

def creer_dossiers():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)