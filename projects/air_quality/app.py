
import json
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Soft Sensor - Air Quality",
    page_icon="🌍",
    layout="wide"
)

DOSSIER_RESULTATS = Path("resultats")

st.title("🌍 Capteur logiciel de qualité de l'air")
st.markdown(
    "### Estimation de CO, benzène, NOx et NO2 "
    "à partir de huit capteurs à faible coût."
)

st.info(
    "Projet basé sur le jeu de données AirQuality UCI. "
    "Chaque gaz possède son propre modèle de prédiction."
)

# --------------------------------------------------
# CHOIX DE LA CAMPAGNE
# --------------------------------------------------

fichiers = sorted(
    DOSSIER_RESULTATS.glob("qualite_air_graine_*/metriques.json")
)

if not fichiers:
    st.error("Aucun résultat trouvé. Lance d'abord : python main.py")
    st.stop()

campagnes = {
    f.parent.name: f
    for f in fichiers
}

choix = st.sidebar.selectbox(
    "Choisir une campagne",
    list(campagnes.keys())
)

fichier_json = campagnes[choix]

with open(fichier_json, "r", encoding="utf-8") as f:
    data = json.load(f)

details = data.get("details", {})

if not details:
    st.error("Le fichier JSON ne contient pas les résultats détaillés.")
    st.stop()

gaz_liste = list(details.keys())

# --------------------------------------------------
# MENU
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Tableau de bord",
        "Performances des modèles",
        "Validation scientifique",
        "Comparaison des modèles",
        "Données et méthodologie"
    ]
)

# --------------------------------------------------
# TABLEAU DE BORD
# --------------------------------------------------

if page == "Tableau de bord":

    st.header("Tableau de bord")

    nb_valides = sum(
        1 for g in gaz_liste
        if details[g].get("valide", False)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Nombre de gaz", len(gaz_liste))
    c2.metric("Gaz validés", nb_valides)
    c3.metric("Gaz non validés", len(gaz_liste) - nb_valides)
    c4.metric("Graine", data.get("graine", "N/A"))

    st.divider()

    st.subheader("État des capteurs logiciels")

    tableau = []

    for g in gaz_liste:
        r = details[g]
        m = r["modele_retenu"]

        tableau.append({
            "Gaz": g,
            "Modèle retenu": r["retenu"],
            "R": m.get("R"),
            "RMSE": m.get("RMSE"),
            "MAE": m.get("MAE"),
            "Statut": "VALIDÉ" if r["valide"] else "NON VALIDÉ"
        })

    df = pd.DataFrame(tableau)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Résultat global")

    if data.get("valide", False):
        st.success("Tous les gaz respectent les critères d'acceptation.")
    else:
        st.warning(
            f"{nb_valides} gaz sur {len(gaz_liste)} respectent "
            "les critères d'acceptation."
        )

    st.caption(
        "Le statut est calculé à partir des critères définis dans config.py."
    )

# --------------------------------------------------
# PERFORMANCES
# --------------------------------------------------

elif page == "Performances des modèles":

    st.header("Performances individuelles")

    gaz = st.selectbox("Sélectionner un gaz", gaz_liste)

    r = details[gaz]
    m = r["modele_retenu"]

    st.subheader(f"Résultats pour {gaz}")

    a, b, c = st.columns(3)

    a.metric("Corrélation R", f"{m['R']:.4f}")
    b.metric("RMSE", f"{m['RMSE']:.4f}")
    c.metric("MAE", f"{m['MAE']:.4f}")

    st.write("Modèle retenu :", r["retenu"])
    st.write("Nombre de neurones :", r["neurones"])

    st.divider()

    st.subheader("Répartition des observations")

    obs = r.get("observations", {})

    obs_df = pd.DataFrame({
        "Bloc": ["Apprentissage", "Validation", "Contrôle"],
        "Nombre d'observations": [
            obs.get("apprentissage", 0),
            obs.get("validation", 0),
            obs.get("controle", 0)
        ]
    })

    st.bar_chart(
        obs_df.set_index("Bloc")
    )

    st.subheader("Erreurs de validation")

    erreurs = r.get("erreur_validation", {})

    if erreurs:
        err_df = pd.DataFrame({
            "Modèle": list(erreurs.keys()),
            "Erreur normalisée": list(erreurs.values())
        })

        st.bar_chart(err_df.set_index("Modèle"))

# --------------------------------------------------
# VALIDATION SCIENTIFIQUE
# --------------------------------------------------

elif page == "Validation scientifique":

    st.header("Validation scientifique")

    gaz = st.selectbox("Sélectionner un gaz", gaz_liste)

    r = details[gaz]
    lignes = data.get("criteres", {}).get(gaz, [])

    if not lignes:
        st.warning("Aucun critère disponible pour ce gaz.")
        st.stop()

    st.subheader(f"Critères d'acceptation : {gaz}")

    df = pd.DataFrame(lignes)

    if "ok" in df.columns:
        df["Résultat"] = df["ok"].map({
            True: "Respecté",
            False: "Non respecté"
        })

    st.dataframe(df, use_container_width=True, hide_index=True)

    nb_ok = sum(1 for x in lignes if x.get("ok", False))
    nb_total = len(lignes)

    st.metric("Critères respectés", f"{nb_ok}/{nb_total}")

    if r["valide"]:
        st.success(f"{gaz} : VALIDÉ")
    else:
        st.error(f"{gaz} : NON VALIDÉ")

    st.caption(
        "Les seuils sont définis à l'avance dans config.py "
        "et ne sont pas modifiés par l'application."
    )

# --------------------------------------------------
# COMPARAISON DES MODÈLES
# --------------------------------------------------

elif page == "Comparaison des modèles":

    st.header("Comparaison des modèles")

    gaz = st.selectbox("Sélectionner un gaz", gaz_liste)

    r = details[gaz]

    comparaison = []

    for nom in ["lineaire", "mlp", "modele_retenu"]:
        met = r.get(nom, {})

        if met:
            comparaison.append({
                "Modèle": nom.capitalize(),
                "R": met.get("R"),
                "RMSE": met.get("RMSE"),
                "MAE": met.get("MAE"),
                "Biais": met.get("biais")
            })

    df = pd.DataFrame(comparaison)

    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Comparaison des RMSE")

    if not df.empty:
        st.bar_chart(
            df.set_index("Modèle")[["RMSE"]]
        )

    st.warning(
        "L'ensemble est présenté à titre comparatif. "
        "Il ne doit pas être choisi sur la base du bloc de contrôle. "
        "Sa sélection doit être faite sur la validation."
    )

# --------------------------------------------------
# DONNÉES ET MÉTHODOLOGIE
# --------------------------------------------------

elif page == "Données et méthodologie":

    st.header("Données et méthodologie")

    st.subheader("Jeu de données")

    st.write("Nom : AirQuality UCI")
    st.write("Nombre de lignes chargées : 9 357")
    st.write("Nombre d'entrées : 8")
    st.write("Nombre de sorties : 4")
    st.write("Période d'échantillonnage : 1 heure")

    st.subheader("Entrées du capteur logiciel")

    entrees = [
        "PT08.S1(CO)",
        "PT08.S2(NMHC)",
        "PT08.S3(NOx)",
        "PT08.S4(NO2)",
        "PT08.S5(O3)",
        "Température (T)",
        "Humidité relative (RH)",
        "Humidité absolue (AH)"
    ]

    for x in entrees:
        st.write("•", x)

    st.subheader("Gaz estimés")

    for g in gaz_liste:
        st.write("•", g)

    st.subheader("Chaîne de traitement")

    etapes = [
        "Chargement du jeu de données",
        "Détection des valeurs invalides (-200)",
        "Nettoyage des entrées",
        "Construction des variables retardées",
        "Alignement indépendant de chaque gaz",
        "Découpage chronologique : 55 % / 20 % / 25 %",
        "Apprentissage du modèle linéaire",
        "Optimisation du MLP sur validation",
        "Évaluation finale sur le bloc de contrôle",
        "Vérification des critères scientifiques"
    ]

    for i, etape in enumerate(etapes, 1):
        st.write(f"{i}. {etape}")

    st.subheader("Limite méthodologique")

    st.warning(
        "Le prétraitement actuel utilise un Hampel centré et une "
        "interpolation pouvant exploiter des observations futures. "
        "Les résultats correspondent donc à une étude historique "
        "hors ligne et ne démontrent pas encore un fonctionnement "
        "en temps réel."
    )

# --------------------------------------------------
# PIED DE PAGE
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("Projet Soft Sensor - AirQuality UCI")
st.sidebar.caption("Interface développée avec Streamlit")
