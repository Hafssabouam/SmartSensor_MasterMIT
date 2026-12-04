"""Paramètres de l'exploration du capteur logiciel CO."""

from pathlib import Path

RACINE = Path(__file__).resolve().parent
CLASSEUR = RACINE / "Hiba_Temperature_Modulation_Simplifie.xlsx"
FEUILLE_DONNEES = "Donnees_Soft_Sensor"
DOSSIER_ETAPE1 = RACINE / "resultats" / "etape1"

PROCEDE = "Estimation du CO par réseau de capteurs résistifs"
CIBLE = "CO (ppm)"
ENTREES_PRINCIPALES = tuple(f"R{i} (MOhm)" for i in range(1, 15))
ENTREES_COMPLEMENTAIRES = (
    "Humidity (%r.h.)",
    "Temperature (C)",
    "Flow rate (mL/min)",
    "Heater voltage (V)",
)
HORODATAGE = "Date_heure"
JOUR = "Jour_experience"
PARTITION = "Partition_chronologique"
TEMPS_EXPERIENCE = "Time (s)"
PARTITIONS = ("Train", "Validation", "Test")
COLONNES_NUMERIQUES = (TEMPS_EXPERIENCE, CIBLE, *ENTREES_COMPLEMENTAIRES, *ENTREES_PRINCIPALES)
COLONNES_ATTENDUES = (HORODATAGE, JOUR, PARTITION, *COLONNES_NUMERIQUES)

PAS_NOMINAL_S = 60
# Tolérance descriptive de la moitié d'une fenêtre, sans correction des mesures.
TOLERANCE_PAS_S = PAS_NOMINAL_S / 2
SENTINELLE_TUTORIEL = -9999

DOSSIER_ETAPE2 = RACINE / "resultats" / "etape2"
FENETRE_HAMPEL = 41
SEUIL_GLOBAL = 3.0
SEUIL_HAMPEL_GLISSANT = 6.0
TROU_MAX = 3
DEBIT = "Flow rate (mL/min)"

DOSSIER_ETAPE3 = RACINE / "resultats" / "etape3"
RETARDS_REFERENCE = {colonne: (0,) for colonne in ENTREES_PRINCIPALES}
RETARD_MAX_ETUDE = 15

DOSSIER_ETAPE4 = RACINE / "resultats" / "etape4"

DOSSIER_ETAPE5 = RACINE / "resultats" / "etape5"
TAILLES_MLP = (5, 10, 15, 20, 30)
GRAINE_MLP = 42
EPOQUES_MLP = 400
PATIENCE_MLP = 40

# Étape 6 : proposition pédagogique établie avant toute prédiction sur Test.
# Validation de l'utilisateur requise avant l'évaluation finale.
DOSSIER_ETAPE6 = RACINE / "resultats" / "etape6"
CRITERES_CO = {
    "R_min": 0.90,               # Seuil pédagogique du tutoriel.
    "RMSE_max_ppm": 3.0,         # 15 % de la plage de CO de Train (0–20 ppm).
    "gain_min": 1.05,            # Ratio RMSE linéaire / RMSE MLP du tutoriel.
    "biais_relatif_max": 0.20,    # |biais| / écart-type du CO mesuré sur Test.
}
QUANTILE_PICS_CO = 0.95
SEUIL_PICS_CO_PPM = 20.0          # Quantile 95 % de Train, égal au maximum.
PICS_CO_INCLUSIFS = True          # Inclut le palier à 20 ppm pour les deux séries.
TOLERANCE_PICS_ECHANTILLONS = 3   # De part et d'autre, à l'intérieur du segment.

DOSSIER_ETAPE7 = RACINE / "resultats" / "etape7"
CUSUM_K = 1.0
CUSUM_Z_MAX = 3.0
CUSUM_H_MIN = 20.0
CUSUM_MARGE = 2.5
SUPERVISION_Z_PIC = 8.0
# Train et Validation contiennent tous deux des paliers exacts de 44 points.
GEL_N_MIN = 45
GEL_VARIATION_MIN_PPM = 2.22  # Espacement nominal des paliers du CO.

DOSSIER_ETAPE8 = RACINE / "resultats" / "etape8"
GRAINES_ROBUSTESSE = (1, 2, 3, 4, 5)
