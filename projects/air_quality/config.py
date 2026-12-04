"""Configuration de VOTRE projet : capteur logiciel « qualité de l'air ».

Un SEUL capteur logiciel, sur UN SEUL jeu de données (AirQuality, UCI : une station de mesure en Italie,
un point par heure). Il reçoit les 8 mesures bon marché (5 capteurs chimiques, température,
humidité) et estime ensemble les 4 gaz mesurés par l'analyseur de référence (coûteux) :
CO, benzène, NOx et NO2. Le tutoriel prévoit déjà ce cas (modèle à plusieurs sorties, chap. 12.3).

IMPORTANT : les critères d'acceptation ci-dessous ont été écrits AVANT la première exécution.
Ils découlent du besoin d'un exploitant (fraction d'un seuil réglementaire), pas des résultats.
Ne les modifiez pas après avoir vu les résultats (tutoriel, chap. 9, piège fréquent).
"""
GRAINE = 2024101          # <-- REMPLACEZ par votre numéro d'étudiant (0 à 4 : réservé au tutoriel)

# Numéros d'étudiant de tous les membres du groupe (à remplacer) : sert à campagne.py (chap. 11.4)
GRAINES_GROUPE = [2024101, 2024102, 2024103]

FICHIER = "AirQualityUCI.csv"     # dans le dossier donnees/
TS_MIN = 60.0                     # période d'échantillonnage : 1 heure

# Entrées du capteur logiciel (colonnes du fichier)
ENTREES = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH"]

# Un gaz = une sortie. Pour chacun :
#   capteur_principal / signe_attendu : le capteur chimique censé répondre à ce gaz et le signe de son
#       gain (hypothèse physique à confirmer avec la fiche constructeur), pour l'essai de sensibilité ;
#   criteres : exigences fixées avant les résultats.
GAZ = {
    "CO": {
        "colonne": "CO(GT)", "unite": "mg/m3",
        "capteur_principal": "PT08.S1(CO)", "signe_attendu": +1,
        # Besoin : erreur typique <= 5 % de la valeur limite de 10 mg/m3 (moyenne sur 8 h)
        "criteres": {"R_min": 0.90, "RMSE_max": 0.50, "gain_min": 1.05, "biais_max": 0.20},
    },
    "C6H6": {
        "colonne": "C6H6(GT)", "unite": "ug/m3",
        "capteur_principal": "PT08.S2(NMHC)", "signe_attendu": +1,
        # Besoin : erreur typique <= 30 % de la valeur limite annuelle de 5 ug/m3
        "criteres": {"R_min": 0.90, "RMSE_max": 1.5, "gain_min": 1.05, "biais_max": 0.20},
    },
    "NOx": {
        "colonne": "NOx(GT)", "unite": "ppb",
        "capteur_principal": "PT08.S3(NOx)", "signe_attendu": -1,  # l'oxyde de tungstène baisse quand NOx monte
        # Besoin : erreur typique <= 60 ppb (environ le quart de la moyenne observée)
        "criteres": {"R_min": 0.90, "RMSE_max": 60.0, "gain_min": 1.05, "biais_max": 0.20},
    },
    "NO2": {
        "colonne": "NO2(GT)", "unite": "ug/m3",
        "capteur_principal": "PT08.S4(NO2)", "signe_attendu": +1,
        # Besoin : erreur typique <= 25 ug/m3 (environ 12 % de la valeur limite horaire de 200 ug/m3)
        "criteres": {"R_min": 0.90, "RMSE_max": 25.0, "gain_min": 1.05, "biais_max": 0.20},
    },
}

REGLAGES = {
    "retards_communs": [0],        # Ts = 1 h : la réponse des capteurs est instantanée à cette échelle
    "fractions": (0.55, 0.20),     # apprentissage, validation ; le reste (25 %) = contrôle
    "grille_cachees": (2, 4, 8, 11, 16, 24),   # nombre de neurones : choisi sur la VALIDATION
    "decalage_cible": 0,           # pas de retard d'analyseur à compenser
    "n_graines_ensemble": 5,       # amélioration choisie (chap. 13) : moyenne de 5 réseaux
}
