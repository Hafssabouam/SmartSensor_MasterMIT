"""CO Smart Sensor, interface des livrables du projet."""

from hashlib import sha256
from io import BytesIO

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config as cfg
from interface import donnees as data

NAVIGATION = (
    "Tableau de bord", "Importation des données", "Prédiction du CO",
    "Comparaison des modèles", "Supervision et CUSUM", "Rapport et résultats",
)
ETAPES = (
    "Chargement et exploration", "Nettoyage", "Régresseurs et découpage",
    "Référence linéaire", "Réseau MLP", "Validation finale", "Supervision", "Assemblage et robustesse",
)
COULEURS = {
    "Mesuré": "#132647", "Linéaire": "#587097", "MLP": "#175DF5",
    "CO original": "#132647", "Analyseur": "#7387A4", "Estimation brute": "#175DF5",
    "Publié": "#007C91", "CUSUM+": "#175DF5", "CUSUM−": "#A34624",
    "Train": "#587097", "Validation": "#175DF5",
}
MESURES = ["R", "R2", "RMSE (ppm)", "MAE (ppm)", "Biais (ppm)"]


def nombre(valeur, decimales=3):
    return f"{valeur:,.{decimales}f}".replace(",", " ").replace(".", ",")


def titre(texte, description):
    st.title(texte)
    st.caption(description)


def kpis(articles):
    for col, (label, valeur, aide, icone) in zip(st.columns(len(articles)), articles, strict=True):
        with col:
            with st.container(border=True):
                st.markdown(f"**:blue[:material/{icone}:] {label}**")
                st.metric(label, valeur, label_visibility="collapsed")
                st.caption(aide)


def graphique(fig, hauteur=400):
    fig.update_layout(
        height=hauteur, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font={"family": "Arial, sans-serif", "color": "#132647"},
        margin={"l": 24, "r": 20, "t": 32, "b": 30},
        legend={"orientation": "h", "y": 1.12, "title_text": ""},
        separators=", ",
    )
    fig.update_xaxes(gridcolor="#E8EDF5", automargin=True)
    fig.update_yaxes(gridcolor="#E8EDF5", automargin=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "locale": "fr",
                                                 "modeBarButtonsToRemove": ["select2d", "lasso2d"]})


def trajectoires(table, colonnes, unite="CO (ppm)", fig=None):
    if fig is None:
        fig = go.Figure()
    for nom in colonnes:
        for i, (_, bloc) in enumerate(table.groupby("Segment", sort=False)):
            fig.add_scatter(x=bloc[cfg.HORODATAGE], y=bloc[nom], name=nom, mode="lines",
                            legendgroup=nom, showlegend=i == 0,
                            line={"color": COULEURS.get(nom, "#175DF5"), "width": 1.3},
                            hovertemplate="%{x|%d/%m/%Y %H:%M}<br>%{y:.3f}<extra>%{fullData.name}</extra>")
    fig.update_layout(xaxis_title="Horodatage", yaxis_title=unite, hovermode="x unified")
    fig.update_xaxes(tickformat="%d/%m<br>%H:%M")
    return fig


def historique_test():
    table = data.csv(6, "predictions_residus.csv")
    table[cfg.HORODATAGE] = pd.to_datetime(table[cfg.HORODATAGE])
    return table


def performances():
    validation = data.csv(5, "metriques.csv")
    test = data.csv(6, "metriques.csv").assign(Partition="Test")
    cols = ["Modèle", "Partition", *MESURES]
    return pd.concat([validation[cols], test[cols]], ignore_index=True)


def barres(table, mesure):
    fig = px.bar(table, x="Partition", y=mesure, color="Modèle", barmode="group",
                 category_orders={"Partition": ["Train", "Validation", "Test"]},
                 color_discrete_map=COULEURS, text_auto=".3f")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(yaxis_title=mesure.replace("R2", "R²"), xaxis_title="")
    return fig


def dashboard():
    titre("Tableau de bord", "Estimation du CO à partir de 14 résistances · Bilan validé sur le bloc Test")
    bilan = data.fichier_json(8, "metriques.json")
    scores = data.csv(6, "metriques.csv").set_index("Modèle")
    mlp = scores.loc["MLP"]
    hyper = bilan["mlp"]["hyperparametres"]
    kpis([
        ("Observations", nombre(bilan["dataset"]["lignes"], 0), "Classeur de référence", "database"),
        ("RMSE du MLP", f"{nombre(mlp['RMSE (ppm)'])} ppm", "Bloc Test", "monitoring"),
        ("R² du MLP", f"{nombre(100 * mlp['R2'], 2)} %", "Bloc Test", "trending_up"),
        ("Architecture MLP", f"14–{hyper['hidden_layer_sizes'][0]}–1", f"Graine {hyper['random_state']}", "hub"),
    ])
    a, b = st.columns((3, 2))
    with a:
        st.subheader("CO mesuré et estimé")
        graphique(trajectoires(historique_test(), ["Mesuré", "MLP", "Linéaire"]))
    with b:
        st.subheader("Erreur par modèle")
        graphique(barres(performances().query("Partition == 'Test'"), "RMSE (ppm)"))
    verdict = bilan["verdict_pedagogique"]
    message = f"Verdict pédagogique · {verdict}"
    (st.success if verdict == "OK" else st.warning)(message, icon=":material/fact_check:")
    st.dataframe(data.csv(6, "criteres.csv"), hide_index=True, width="stretch")
    st.caption(f"Rappel du MLP à CO ≥ 20 ppm sur Test · {nombre(100 * mlp['Rappel CO élevé'], 2)} %.")


def importation():
    titre("Importation des données", "Contrôlez un classeur Excel ou explorez le fichier original.")
    origine = st.radio("Source des données", ["Classeur original", "Fichier Excel importé"], horizontal=True)
    contenu = None
    if origine == "Fichier Excel importé":
        upload = st.file_uploader("Classeur Excel", type=["xlsx"], key="controle_excel")
        if upload is None:
            return
        contenu = upload.getvalue()
    try:
        table, feuille = data.lire_excel(contenu)
    except Exception:
        st.error("Lecture impossible. Vérifiez que le fichier est un classeur .xlsx valide et lisible.")
        return
    verif = data.audit(table, cfg.COLONNES_ATTENDUES)
    manquantes = int(table.isna().sum().sum())
    kpis([
        ("Observations", nombre(len(table), 0), feuille, "table_rows"),
        ("Colonnes", str(len(table.columns)), f"{len(cfg.COLONNES_ATTENDUES)} attendues", "view_column"),
        ("Cellules manquantes", nombre(manquantes, 0), "Toutes colonnes confondues", "rule"),
    ])
    apercu, controle, stats = st.tabs(["Aperçu", "Colonnes et unités", "Statistiques"])
    with apercu:
        st.dataframe(table.head(100), hide_index=True, width="stretch")
        st.caption("Aperçu limité aux 100 premières lignes.")
    with controle:
        st.caption("Les unités sont contrôlées à partir des en-têtes. Les valeurs seules ne permettent pas de confirmer l’unité physique.")
        st.dataframe(verif, hide_index=True, width="stretch")
        supplementaires = sorted(set(table.columns) - set(cfg.COLONNES_ATTENDUES), key=str)
        if supplementaires:
            st.caption("Colonnes supplémentaires · " + ", ".join(map(str, supplementaires)))
    with stats:
        numeriques = table[[col for col in data.UNITES if col in table]].apply(pd.to_numeric, errors="coerce")
        if numeriques.empty:
            st.info("Aucune mesure numérique reconnue.")
        else:
            st.dataframe(numeriques.describe().T.round(4), width="stretch")


def prediction():
    titre("Prédiction du CO", "Deux estimations en ppm à partir des 14 résistances en MΩ.")
    individuel, lot = st.tabs(["Saisie individuelle", "Prédiction par lot"])
    with individuel:
        bornes, exemples = data.references_train()
        choix = st.selectbox("Exemple issu de Train", list(range(len(exemples))),
                             format_func=lambda i: f"Ligne source {int(exemples.iloc[i]['index']) + 2:,}".replace(",", " "))
        with st.form(f"saisie_{choix}"):
            valeurs = {}
            groupes = st.columns(4)
            for i, nom in enumerate(data.ENTREES):
                with groupes[i % len(groupes)]:
                    valeurs[nom] = st.number_input(
                        nom.replace("MOhm", "MΩ"), value=float(exemples.iloc[choix][nom]),
                        format="%.5f", step=0.1, help=(
                            f"Plage Train · {nombre(bornes.at['min', nom])} à {nombre(bornes.at['max', nom])} MΩ"
                        ),
                    )
            lancer = st.form_submit_button("Prédire", type="primary", icon=":material/insights:")
        if lancer:
            resultat = data.predire(pd.DataFrame([valeurs])).iloc[0]
            if resultat["État"] in ("Entrées invalides", "Estimation invalide"):
                st.error(f"Estimation indisponible · {resultat['État']}.")
            else:
                kpis([
                    ("Modèle linéaire", f"{nombre(resultat['Linéaire (ppm)'])} ppm", "Estimation brute", "show_chart"),
                    ("Modèle MLP", f"{nombre(resultat['MLP (ppm)'])} ppm", "Estimation brute", "hub"),
                ])
            if resultat["Entrées hors domaine"]:
                st.warning(f"Hors des plages de Train · {resultat['Entrées hors domaine']}.")
            if resultat["Estimation négative"]:
                st.warning("Au moins une estimation est négative. Les valeurs affichées sont les sorties brutes.")
    with lot:
        st.caption("Le classeur doit contenir les 14 en-têtes R1 (MOhm) à R14 (MOhm). Les autres colonnes sont facultatives.")
        exemple_excel = BytesIO()
        exemples[data.ENTREES].to_excel(exemple_excel, index=False, engine="openpyxl")
        st.download_button("Télécharger cinq lignes de Train", exemple_excel.getvalue(),
                           file_name="exemples_train.xlsx", on_click="ignore",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        upload = st.file_uploader("Classeur à prédire", type=["xlsx"], key="prediction_excel")
        if upload is None:
            st.session_state.pop("resultat_lot", None)
            return
        contenu = upload.getvalue()
        empreinte = sha256(contenu).digest()
        if st.button("Prédire le lot", type="primary"):
            st.session_state.pop("resultat_lot", None)
            try:
                table, _ = data.lire_excel(contenu)
                resultat = data.predire(table)
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Le classeur ne peut pas être lu.")
            else:
                export = pd.concat([table, resultat], axis=1)
                st.session_state["resultat_lot"] = (empreinte, export, resultat)
        archive = st.session_state.get("resultat_lot")
        if archive is not None and archive[0] == empreinte:
            _, export, resultat = archive
            st.write(f"{nombre(len(resultat), 0)} lignes · {nombre(resultat['MLP (ppm)'].notna().sum(), 0)} estimations MLP.")
            st.dataframe(export.head(100), hide_index=True, width="stretch")
            st.download_button("Télécharger les prédictions CSV",
                               export.to_csv(sep=";", index=False).encode("utf-8-sig"),
                               file_name="predictions_co.csv", mime="text/csv", on_click="ignore")


def comparaison():
    titre("Comparaison des modèles", "Performances validées, comportement des résidus et sensibilité à l’initialisation.")
    table = performances()
    synthese, apprentissage, residus, robustesse = st.tabs(
        ["Performances", "Apprentissage", "Résidus sur Test", "Robustesse"]
    )
    with synthese:
        st.dataframe(table.rename(columns={"R2": "R²"}).round(5), hide_index=True, width="stretch")
        mesure = st.selectbox("Indicateur à comparer", MESURES, index=2,
                              format_func=lambda nom: nom.replace("R2", "R²"))
        graphique(barres(table, mesure))
        st.caption("Le biais est calculé comme CO mesuré moins CO estimé.")
    with apprentissage:
        courbes = data.csv(5, "courbes_apprentissage.csv")
        taille = st.selectbox("Neurones cachés", sorted(courbes["Neurones"].unique()))
        filtrer = courbes.loc[courbes["Neurones"].eq(taille)]
        courbe = filtrer.melt(id_vars="Époque", value_vars=["Train", "Validation"],
                              var_name="Partition", value_name="RMSE (ppm)")
        fig = px.line(courbe, x="Époque", y="RMSE (ppm)", color="Partition", color_discrete_map=COULEURS)
        meilleure = data.csv(5, "architectures_validation.csv").set_index("Neurones").at[taille, "Meilleure époque"]
        fig.add_vline(x=int(meilleure), line_dash="dash", annotation_text=f"Meilleure époque · {meilleure}")
        graphique(fig)
        st.dataframe(data.csv(5, "architectures_validation.csv").rename(columns={"R2": "R²"}).round(5),
                     hide_index=True, width="stretch")
    with residus:
        historique = historique_test()
        methode = st.radio("Modèle des résidus", ["MLP", "Linéaire"], horizontal=True)
        col = f"Résidu {methode}"
        retard = data.csv(6, "autocorrelation.csv")
        col_a, col_b = st.columns(2)
        with col_a:
            graphique(trajectoires(historique, [col], "Résidu (ppm)"), 350)
        with col_b:
            fig = px.histogram(historique, x=col, nbins=40, labels={col: "Résidu (ppm)"})
            fig.update_yaxes(title_text="Effectif")
            graphique(fig, 350)
        st.subheader("Autocorrélation intra-segment")
        fig = px.line(retard, x="Retard", y=["Linéaire", "MLP"], markers=True, color_discrete_map=COULEURS,
                      labels={"value": "Autocorrélation", "Retard": "Retard (échantillons)"})
        graphique(fig, 330)
        st.image(cfg.DOSSIER_ETAPE6 / ("03_residus_mlp.png" if methode == "MLP" else "02_residus_lineaire.png"),
                 caption="Diagnostic à quatre panneaux du modèle sélectionné", width="stretch")
    with robustesse:
        graines = data.csv(8, "robustesse_validation.csv")
        fig = px.bar(graines, x=graines["Graine"].astype(str), y="RMSE (ppm)",
                     text_auto=".3f", labels={"x": "Graine"})
        officiel = table.loc[table["Modèle"].eq("MLP") & table["Partition"].eq("Validation"), "RMSE (ppm)"].item()
        fig.add_hline(y=officiel, line_dash="dash", annotation_text="Graine officielle 42")
        graphique(fig)
        st.dataframe(graines.round(5), hide_index=True, width="stretch")
        st.dataframe(data.csv(8, "robustesse_synthese.csv").round(5), hide_index=True, width="stretch")


def supervision():
    titre("Supervision et CUSUM", "Rejeu historique et scénarios simulés à partir des résultats de l’étape 7.")
    scenarios = {"Test original": "rejeu", "Maintenance": "maintenance", "Biais": "biais",
                 "Dérive": "dérive", "Gel": "gel"}
    choix = st.selectbox("Rejeu à afficher", list(scenarios))
    nom = scenarios[choix]
    table = data.csv(7, f"{nom}.csv")
    table[cfg.HORODATAGE] = pd.to_datetime(table[cfg.HORODATAGE])
    h = data.fichier_json(7, "calibration.json")["h"]
    alarmes = table.loc[table["Alarme"].notna(), [cfg.HORODATAGE, "Alarme", "Source"]]
    if nom == "rejeu":
        st.info("Historique réel · Bloc Test rejoué sans perturbation. Les événements du superviseur sont des diagnostics.")
    else:
        st.warning(f"Simulation · {choix}. Une copie de l’analyseur historique a été perturbée pour ce scénario.")
        scenario = data.csv(7, "scenarios_simules.csv").set_index("Scénario").loc[nom]
        delai = (f"{int(scenario['Délai (échantillons)'])} éch. · ≈ "
                 f"{nombre(scenario['Délai (minutes approx.)'], 0)} min") if scenario["Détectée"] else "Non détectée"
        st.write(f"**Délai de détection** · {delai}")
    sources = table["Source"].value_counts()
    kpis([
        ("Seuil officiel h", nombre(h, 2), "Calibré sur Validation", "tune"),
        ("Alarmes", nombre(len(alarmes), 0), "Événements consignés dans ce rejeu", "notifications"),
        ("Source logicielle", nombre(sources.get("logiciel", 0), 0), "Valeurs publiées par le MLP", "hub"),
    ])
    if "Panne simulée" in table:
        plage = table.loc[table["Panne simulée"], cfg.HORODATAGE]
    else:
        plage = pd.Series(dtype="datetime64[ns]")
    for colonnes, unite in ((["CO original", "Analyseur", "Estimation brute", "Publié"], "CO (ppm)"),
                             (["CUSUM+", "CUSUM−"], "Cumul CUSUM")):
        fig = trajectoires(table, colonnes, unite)
        if "CUSUM+" in colonnes:
            fig.add_hline(y=h, line_dash="dash", annotation_text=f"h = {nombre(h, 2)}")
        if not plage.empty:
            fig.add_vrect(x0=plage.iloc[0], x1=plage.iloc[-1], fillcolor="#F0AD4E", opacity=0.17, line_width=0)
        for instant in alarmes[cfg.HORODATAGE]:
            fig.add_vline(x=instant, line_dash="dot", line_color="#A34624")
        graphique(fig, 350)
    st.subheader("État et source de publication")
    nombres = table.groupby(["Source", "État"], as_index=False).size()
    fig = px.bar(nombres, x="Source", y="size", color="État", labels={"size": "Nombre de points"})
    graphique(fig, 290)
    if alarmes.empty:
        st.caption("Aucune alarme consignée dans ce rejeu.")
    else:
        st.dataframe(alarmes, hide_index=True, width="stretch")
    col_etat = [cfg.HORODATAGE, "Analyseur", "Publié", "Source", "État", "Cause", "Motif logiciel indisponible"]
    with st.expander("Journal de publication"):
        st.dataframe(table[col_etat], hide_index=True, width="stretch")
    with st.expander("Bilan des quatre pannes simulées"):
        st.dataframe(data.csv(7, "scenarios_simules.csv"), hide_index=True, width="stretch")


def rapport():
    titre("Rapport et résultats", "Les huit étapes, les graphiques validés et les fichiers exportables.")
    bilan = data.fichier_json(8, "metriques.json")
    st.subheader("Téléchargements")
    chemin = st.selectbox("Fichier de résultats", data.fichiers_resultats({".csv", ".json", ".md"}),
                          format_func=lambda p: p.relative_to(data.RESULTATS).as_posix(),
                          index=None, placeholder="Sélectionner un fichier CSV, JSON ou Markdown")
    if chemin is not None:
        mime = {".csv": "text/csv", ".json": "application/json", ".md": "text/markdown"}[chemin.suffix]
        st.download_button("Télécharger le fichier", chemin.read_bytes(), file_name=chemin.name,
                           mime=mime, on_click="ignore")
    fichier = cfg.DOSSIER_ETAPE8 / "rapport.md"
    st.download_button("Télécharger le rapport Markdown", fichier.read_bytes(),
                       file_name=fichier.name, mime="text/markdown", on_click="ignore")
    st.subheader("Graphiques des huit étapes")
    for numero, nom in enumerate(ETAPES, 1):
        with st.expander(f"{numero}. {nom}", expanded=numero == 1):
            dossier = data.RESULTATS / f"etape{numero}"
            for figure in sorted(dossier.glob("*.png")):
                st.image(figure, caption=figure.stem.replace("_", " "), width="stretch")
    st.subheader("Limites du modèle")
    for limite in bilan["limites"]:
        st.markdown(f"- {limite}")
    st.caption("Le verdict et le rejeu s’inscrivent dans le cadre pédagogique du projet.")


def main():
    st.set_page_config(page_title="CO Smart Sensor", page_icon=":material/sensors:",
                       layout="wide", initial_sidebar_state="auto")
    st.markdown("""
        <style>
        [data-testid="stSidebar"] { background: #101F3A; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: #F5F8FF; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .35rem 0; }
        [data-testid="stSidebar"] button { color: #F5F8FF; }
        [data-testid="stMainBlockContainer"] { max-width: 1440px; padding-top: 2.6rem; }
        [data-testid="stMetricValue"] { color: #175DF5; font-weight: 750; }
        [data-testid="stAppDeployButton"] { display: none; }
        [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetric"]) { background: #FFFFFF; }
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stVerticalBlock"] > div[style*="border"] { border-radius: 14px; }
        </style>
        """, unsafe_allow_html=True)
    with st.sidebar:
        st.subheader(":material/sensors: CO Smart Sensor")
        st.caption("Capteur logiciel de monoxyde de carbone")
        choix = st.radio("Navigation", NAVIGATION)
        st.divider()
        st.caption("Projet pédagogique · Historique expérimental")
    pages = (dashboard, importation, prediction, comparaison, supervision, rapport)
    pages[NAVIGATION.index(choix)]()


if __name__ == "__main__":
    main()
