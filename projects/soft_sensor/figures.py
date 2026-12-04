"""Graphiques d'exploration du bloc d'apprentissage."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import config as cfg


def _sauver(fig, chemin):
    try:
        fig.savefig(chemin, dpi=150)
    finally:
        plt.close(fig)


def evolution(apprentissage, chemin):
    """Tracer le CO et les résistances sans relier les expériences ou les ruptures."""
    dates = apprentissage[cfg.HORODATAGE]
    jours = apprentissage[cfg.JOUR]
    rupture = dates.diff().dt.total_seconds().gt(cfg.PAS_NOMINAL_S + cfg.TOLERANCE_PAS_S)
    frontieres = (jours.ne(jours.shift()) | rupture).fillna(True)
    segments = apprentissage.groupby(frontieres.astype("int64").cumsum())
    colonnes = (cfg.CIBLE, *cfg.ENTREES_PRINCIPALES)
    fig, axes = plt.subplots(5, 3, figsize=(16, 12), sharex=True, layout="constrained")
    fig.suptitle("Évolution temporelle des mesures — apprentissage")
    for axe, colonne in zip(axes.flat, colonnes, strict=True):
        for _, segment in segments:
            axe.plot(segment[cfg.HORODATAGE], segment[colonne], linewidth=0.6,
                     marker=".", markersize=1, color="#ac4619" if colonne == cfg.CIBLE else "#175987")
        axe.set_title(colonne.replace("MOhm", "MΩ"))
        axe.grid(alpha=0.25)
    for axe in axes[-1]:
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        axe.xaxis.set_major_locator(locator)
        axe.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    _sauver(fig, chemin)


def histogrammes(apprentissage, chemin):
    colonnes = (cfg.CIBLE, *cfg.ENTREES_PRINCIPALES, *cfg.ENTREES_COMPLEMENTAIRES, cfg.TEMPS_EXPERIENCE)
    fig, axes = plt.subplots(5, 4, figsize=(16, 13), layout="constrained")
    fig.suptitle("Distribution des colonnes numériques — apprentissage")
    for axe, colonne in zip(axes.flat, colonnes, strict=True):
        valeurs = apprentissage[colonne]
        axe.hist(valeurs[np.isfinite(valeurs)], bins=40, color="#175987")
        axe.set_title(colonne.replace("MOhm", "MΩ"))
        axe.set_ylabel("Effectif")
    _sauver(fig, chemin)


def correlations(matrice, chemin):
    etiquettes = [colonne.removesuffix(" (MOhm)") for colonne in matrice.columns]
    fig, axe = plt.subplots(figsize=(11, 9), layout="constrained")
    image = axe.imshow(matrice, cmap="RdBu_r", vmin=-1, vmax=1)
    axe.set_title("Corrélations de Pearson — apprentissage")
    positions = range(len(etiquettes))
    axe.set_xticks(positions, etiquettes, rotation=45, ha="right")
    axe.set_yticks(positions, etiquettes)
    for i, ligne in enumerate(matrice.to_numpy()):
        for j, valeur in enumerate(ligne):
            if np.isfinite(valeur):
                axe.text(j, i, f"{valeur:.2f}", ha="center", va="center", fontsize=7,
                         color="white" if abs(valeur) > 0.68 else "#202020")
    fig.colorbar(image, ax=axe, label="r de Pearson")
    _sauver(fig, chemin)

def comparaison_detecteurs(train, segments, masques, chemin):
    """Afficher les alertes des trois méthodes sur toutes les séries demandées."""
    fig, axes = plt.subplots(4, 4, figsize=(17, 11), sharex=True, layout="constrained")
    fig.suptitle("Comparaison des détecteurs — apprentissage")
    styles = (("o", "#2374ab"), ("x", "#cc6a0a"), ("^", "#992f60"))
    for axe, col in zip(axes.flat, masques["3 sigma"].columns, strict=True):
        for _, bloc in train.groupby(segments, sort=False):
            axe.plot(bloc[cfg.HORODATAGE], bloc[col], color="0.5", linewidth=0.5)
        for (nom, masque), (marqueur, couleur) in zip(masques.items(), styles, strict=True):
            points = train.loc[masque[col]]
            axe.scatter(points[cfg.HORODATAGE], points[col], s=12, marker=marqueur,
                        color=couleur, alpha=0.68, label=nom)
        axe.set_title(col.replace("MOhm", "MΩ"))
        axe.grid(alpha=0.2)
    axes.flat[0].legend(loc="upper right", fontsize=7)
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    axes.flat[0].xaxis.set_major_locator(locator)
    axes.flat[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    _sauver(fig, chemin)


def contexte_alertes(train, segments, masque, chemin):
    """Zoomer sur chaque instant signalé par Hampel glissant dans les résistances."""
    indices = masque.loc[:, cfg.ENTREES_PRINCIPALES].any(axis=1)
    evenements = train.index[indices]
    fig, axes = plt.subplots(max(1, len(evenements)), 2, squeeze=False,
                             figsize=(13, 3 * max(1, len(evenements))), layout="constrained")
    fig.suptitle("Contexte des alertes locales sur les résistances — Train")
    for (axe, contexte), i in zip(axes, evenements):
        t0 = train.at[i, cfg.HORODATAGE]
        minutes = (train[cfg.HORODATAGE] - t0).dt.total_seconds() / 60
        extrait = train.loc[minutes.abs().le(8) & segments.eq(segments.at[i])]
        x = minutes.loc[extrait.index]
        for col in cfg.ENTREES_PRINCIPALES:
            if masque.at[i, col]:
                ligne, = axe.plot(x, extrait[col], ".-", label=col.split()[0])
                axe.scatter(0, train.at[i, col], marker="x", color=ligne.get_color())
        axe.legend(fontsize=7)
        axe.set_ylabel("Résistance (MΩ)")
        axe.set_title(f"{t0:%d/%m %H:%M:%S}")
        contexte.plot(x, extrait[cfg.CIBLE], ".-", color="#a64b22")
        contexte.set_ylabel("CO (ppm)")
        debit = contexte.twinx()
        debit.plot(x, extrait[cfg.DEBIT], ".--", color="#2374ab", alpha=0.65)
        debit.set_ylabel("Débit (mL/min)", color="#2374ab")
        for panneau in (axe, contexte):
            panneau.axvline(0, color="0.3", linestyle=":")
            panneau.set_xlabel("Minutes autour du signalement")
    _sauver(fig, chemin)


def contexte_debit_nul(train, segments, chemin):
    """Montrer le débit nul dans son contexte sans raccorder les expériences."""
    zeros = train.index[train[cfg.DEBIT].eq(0)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    fig.suptitle("Débit nul et changement d’expérience — Train")
    for axe, col in zip(axes, (cfg.DEBIT, cfg.CIBLE), strict=True):
        for i in zeros:
            instant = train.at[i, cfg.HORODATAGE]
            minutes = (train[cfg.HORODATAGE] - instant).dt.total_seconds() / 60
            voisinage = minutes.between(-10, 40)
            for _, bloc in train.loc[voisinage].groupby(segments[voisinage], sort=False):
                axe.plot(minutes.loc[bloc.index], bloc[col], ".-", color="#2374ab")
            axe.scatter(0, train.at[i, col], color="#ad3626", zorder=3)
        axe.set_ylabel(col)
        axe.grid(alpha=0.25)
    axes[-1].set_xlabel("Minutes autour du débit nul")
    _sauver(fig, chemin)


def avant_apres(train, propre, segments, colonnes, chemin):
    fig, axes = plt.subplots(4, 4, figsize=(17, 11), sharex=True, layout="constrained")
    fig.suptitle("Avant et après nettoyage — apprentissage")
    for axe, col in zip(axes.flat, colonnes, strict=True):
        for _, bloc in train.groupby(segments, sort=False):
            dates = bloc[cfg.HORODATAGE]
            axe.plot(dates, bloc[col], color="#1a648e", linewidth=0.9, label="Avant")
            axe.plot(dates, propre.loc[bloc.index, col], "--", color="#e8782b",
                     linewidth=0.65, label="Après")
        axe.set_title(col.replace("MOhm", "MΩ"))
        axe.grid(alpha=0.2)
    axes.flat[0].legend(*[obj[:2] for obj in axes.flat[0].get_legend_handles_labels()], fontsize=7)
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    axes.flat[0].xaxis.set_major_locator(locator)
    axes.flat[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    _sauver(fig, chemin)


def courbes_retards(matrice, chemin):
    """Présenter la corrélation signée de chaque capteur de Train avec le CO."""
    fig, axes = plt.subplots(4, 4, figsize=(15, 10), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle("Corrélations croisées avec le CO — apprentissage")
    for axe, colonne in zip(axes.flat, matrice.columns):
        serie = matrice[colonne]
        axe.plot(serie.index, serie, ".-", color="#175987")
        maximum = serie.abs().idxmax()
        axe.scatter(maximum, serie.loc[maximum], color="#b34d1b", zorder=3)
        axe.axhline(0, color="0.5", linewidth=0.7)
        axe.set_title(colonne.split()[0])
        axe.set_xticks(range(0, len(serie), 3))
        axe.set_ylim(-1, 1)
        axe.grid(alpha=0.2)
    for axe in list(axes.flat)[len(matrice.columns):]:
        axe.set_visible(False)
    fig.supxlabel("Retard du capteur (échantillons, environ une minute chacun)")
    fig.supylabel("Corrélation de Pearson signée")
    _sauver(fig, chemin)


def classement_regresseurs(classement, chemin):
    """Comparer les valeurs absolues de Pearson pour les 14 entrées statiques."""
    fig, axe = plt.subplots(figsize=(9, 6), layout="constrained")
    etiquettes = [nom.split()[0] for nom in classement.index]
    barres = axe.barh(etiquettes, classement, color="#175987")
    axe.bar_label(barres, fmt="%.3f", padding=4)
    axe.invert_yaxis()
    axe.set_xlim(0, 1)
    axe.set_xlabel("|r| avec le CO")
    axe.set_title("Classement des régresseurs à retard zéro — apprentissage")
    _sauver(fig, chemin)


def suivi_lineaire(predictions, chemin_suivi, chemin_residus, modele="référence linéaire"):
    """Tracer le suivi et les résidus en séparant les blocs et expériences."""
    fig_suivi, axes_suivi = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    fig_residus, axes_residus = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    for suivi, residus, (nom, donnees) in zip(axes_suivi, axes_residus, predictions.items(), strict=True):
        for i, (_, bloc) in enumerate(donnees.groupby("Segment", sort=False)):
            temps = bloc[cfg.HORODATAGE]
            suivi.plot(temps, bloc["Mesuré"], color="#1a648e", linewidth=0.85,
                       label="Mesuré" if i == 0 else None)
            suivi.plot(temps, bloc["Estimé"], color="#d66b28", linewidth=0.75,
                       alpha=0.8, label="Estimé" if i == 0 else None)
            residus.plot(temps, bloc["Résidu"], color="#175987", linewidth=0.7)
        suivi.legend(loc="upper right")
        suivi.axhline(0, color="0.5", linewidth=0.7)
        residus.axhline(0, color="0.5", linewidth=0.7)
        suivi.set_ylabel("CO (ppm)")
        residus.set_ylabel("Mesuré − estimé (ppm)")
        for axe in (suivi, residus):
            axe.set_title(nom)
            axe.grid(alpha=0.2)
            locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
            axe.xaxis.set_major_locator(locator)
            axe.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig_suivi.suptitle(f"CO mesuré et estimé — {modele}")
    fig_residus.suptitle("Résidus dans l’ordre chronologique")
    _sauver(fig_suivi, chemin_suivi)
    _sauver(fig_residus, chemin_residus)


def dispersion_lineaire(predictions, chemin):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharex=True, sharey=True, layout="constrained")
    minimum = min(bloc[["Mesuré", "Estimé"]].min().min() for bloc in predictions.values())
    maximum = max(bloc[["Mesuré", "Estimé"]].max().max() for bloc in predictions.values())
    for axe, (nom, bloc) in zip(axes, predictions.items(), strict=True):
        axe.scatter(bloc["Mesuré"], bloc["Estimé"], s=7, alpha=0.15, color="#175987")
        axe.plot([minimum, maximum], [minimum, maximum], "--", color="#b34d1b", label="Identité")
        axe.set_title(nom)
        axe.set_xlabel("CO mesuré (ppm)")
        axe.set_aspect("equal")
        axe.grid(alpha=0.2)
    axes[0].set_ylabel("CO estimé (ppm)")
    axes[0].legend()
    _sauver(fig, chemin)


def coefficients_lineaires(coefficients, chemin):
    fig, axe = plt.subplots(figsize=(9, 6), layout="constrained")
    pentes = coefficients.iloc[1:]
    etiquettes = [nom.split()[0] for nom in pentes.index]
    axe.barh(etiquettes, pentes, color=np.where(pentes >= 0, "#175987", "#c35224"))
    axe.axvline(0, color="0.3", linewidth=0.8)
    axe.invert_yaxis()
    axe.set_xlabel("Coefficient (ppm/MΩ)")
    axe.set_title(f"Coefficients de la référence linéaire — constante {coefficients.iloc[0]:.3f} ppm")
    axe.grid(axis="x", alpha=0.2)
    _sauver(fig, chemin)


def apprentissage_mlp(courbe, meilleure_epoque, chemin):
    fig, axe = plt.subplots(figsize=(9, 5), layout="constrained")
    axe.plot(courbe.index, courbe["Train"], label="Train", color="#175987")
    axe.plot(courbe.index, courbe["Validation"], label="Validation", color="#d66b28")
    axe.axvline(meilleure_epoque, linestyle="--", color="0.3", label=f"Minimum à {meilleure_epoque}")
    axe.set(xlabel="Époque", ylabel="RMSE (ppm)", title="Courbes d’apprentissage du MLP retenu")
    axe.legend()
    axe.grid(alpha=0.25)
    _sauver(fig, chemin)


def architectures_mlp(table, chemin):
    fig, axe = plt.subplots(figsize=(9, 5), layout="constrained")
    axe.plot(table.index, table["RMSE (ppm)"], "o-", color="#175987")
    for neurones, ligne in table.iterrows():
        axe.annotate(f"{int(ligne['Paramètres'])} paramètres", (neurones, ligne["RMSE (ppm)"]),
                     xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    axe.set_xticks(table.index)
    axe.margins(y=0.18)
    axe.set(xlabel="Neurones cachés", ylabel="RMSE (ppm)",
            title="Comparaison des architectures sur Validation")
    axe.grid(alpha=0.25)
    _sauver(fig, chemin)


def comparaison_modeles(table, chemin):
    fig, axe = plt.subplots(figsize=(8, 5), layout="constrained")
    positions = np.arange(2)
    for decalage, (nom, couleur) in zip(
        (-0.18, 0.18), (("Linéaire", "#175987"), ("MLP", "#d66b28")), strict=True
    ):
        barres = axe.bar(positions + decalage, table.loc[nom, "RMSE (ppm)"],
                         width=0.36, color=couleur, label=nom)
        axe.bar_label(barres, fmt="%.3f", padding=4)
    axe.set_xticks(positions, ["Train", "Validation"])
    axe.set(ylabel="RMSE (ppm)", title="Régression linéaire et MLP")
    axe.margins(y=0.18)
    axe.legend()
    _sauver(fig, chemin)


def quatre_plot_residus(donnees, colonne, nom, chemin):
    from scipy import stats

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    temps, lag, hist, qq = axes.flat
    for _, bloc in donnees.groupby("Segment", sort=False):
        temps.plot(bloc[cfg.HORODATAGE], bloc[colonne], linewidth=0.75)
    temps.axhline(0, color="0.4", linewidth=0.7)
    locator = mdates.HourLocator(interval=12)
    temps.xaxis.set_major_locator(locator)
    temps.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    temps.set(title="Évolution temporelle", ylabel="Résidu (ppm)")
    e = donnees[colonne]
    precedent = donnees.groupby("Segment", sort=False)[colonne].shift(1)
    lag.scatter(precedent, e, s=8, alpha=0.25)
    lag.set(title="Diagramme au retard 1", xlabel="Résidu précédent (ppm)", ylabel="Résidu (ppm)")
    hist.hist(e, bins=40)
    hist.set(title="Histogramme", xlabel="Résidu (ppm)", ylabel="Effectif")
    stats.probplot(e, dist="norm", plot=qq)
    qq.set(title="Droite de Henry", xlabel="Quantiles normaux théoriques", ylabel="Résidu ordonné (ppm)")
    fig.suptitle(f"Résidus sur Test — {nom} — mesuré moins estimé")
    _sauver(fig, chemin)


def diagnostics_test(donnees, colonnes, acf, dossier):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    for i, (_, bloc) in enumerate(donnees.groupby("Segment", sort=False)):
        for nom, couleur in zip(colonnes, ("#202020", "#175987", "#d66b28"), strict=True):
            axes[0].plot(bloc[cfg.HORODATAGE], bloc[nom], color=couleur, lw=0.8,
                         label=nom if i == 0 else None)
    axes[0].legend()
    locator = mdates.HourLocator(interval=12)
    axes[0].xaxis.set_major_locator(locator)
    axes[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[0].set(title="CO mesuré et estimations sur Test", ylabel="CO (ppm)")
    minimum, maximum = donnees[colonnes].min().min(), donnees[colonnes].max().max()
    axes[1].plot([minimum, maximum], [minimum, maximum], "k--", lw=0.7, label="Identité")
    for nom, couleur in zip(colonnes[1:], ("#175987", "#d66b28"), strict=True):
        axes[1].scatter(donnees[colonnes[0]], donnees[nom], label=nom, color=couleur, s=8, alpha=0.22)
    axes[1].legend()
    axes[1].set(xlabel="CO mesuré (ppm)", ylabel="CO estimé (ppm)")
    _sauver(fig, dossier / "01_comparaison_test.png")

    fig, axe = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for nom in acf:
        axe.plot(acf.index, acf[nom], ".-", label=nom)
    axe.axhline(0, color="0.4", lw=0.7)
    axe.legend()
    axe.set(title="Autocorrélation des résidus sur Test", xlabel="Retard (échantillons)",
            ylabel="Autocorrélation")
    _sauver(fig, dossier / "04_autocorrelation.png")


def transitions_test(fenetres, colonnes, chemin):
    fig, axe = plt.subplots(figsize=(10, 5), layout="constrained")
    exemples = {}
    for bloc in fenetres:
        mesure = bloc[colonnes[0]]
        sens = mesure.iloc[6:].median() > mesure.iloc[:5].median()
        exemples.setdefault(sens, bloc)
    for i, bloc in enumerate(exemples.values()):
        for nom, couleur in zip(colonnes, ("#202020", "#175987", "#d66b28"), strict=True):
            minutes = (bloc[cfg.HORODATAGE] - bloc[cfg.HORODATAGE].iloc[5]).dt.total_seconds() / 60
            axe.plot(minutes, bloc[nom], ".-", alpha=0.75, color=couleur, label=nom if i == 0 else None)
    if fenetres:
        axe.legend()
    else:
        axe.text(0.5, 0.5, "Aucune transition répondant à la règle de recherche",
                 transform=axe.transAxes, ha="center")
    axe.set(title="Première hausse et première baisse observées", xlabel="Minutes autour de la transition",
            ylabel="CO (ppm)")
    _sauver(fig, chemin)


def traces_supervision(tables, h, dossier):
    """Comparer les signaux, les cumuls et les sources de publication."""
    for nom, table in tables.items():
        fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, layout="constrained")
        fig.suptitle("Rejeu Test non perturbé" if nom == "rejeu" else f"Scénario simulé — {nom}")
        x = np.arange(len(table))
        for _, bloc in table.groupby("Segment", sort=False):
            indices = bloc.index
            for col, couleur in (("CO original", "black"), ("Analyseur", "#b64e32"), ("Publié", "#17698a")):
                axes[0].plot(indices, bloc[col], color=couleur, lw=0.85,
                             label=col if indices[0] == 0 else None)
            for col, couleur in (("CUSUM+", "#175987"), ("CUSUM−", "#d66b28")):
                axes[1].plot(indices, bloc[col], color=couleur, lw=0.8,
                             label=col if indices[0] == 0 else None)
        axes[1].axhline(h, color="black", linestyle="--", label=f"h = {h:.1f}")
        for niveau, source in enumerate(("aucune", "logiciel", "analyseur")):
            positions = x[table["Source"].eq(source)]
            axes[2].scatter(positions, np.full(len(positions), niveau), s=7)
        for i in x[table["Alarme"].ne("")]:
            for axe in axes:
                axe.axvline(i, color="#ab3652", alpha=0.55, lw=0.8)
        if "Panne simulée" in table:
            perturbes = x[table["Panne simulée"]]
            for axe in axes:
                axe.axvspan(perturbes[0], perturbes[-1], color="#de9a51", alpha=0.14)
        axes[0].set_ylabel("CO (ppm)")
        axes[1].set_ylabel("Cumul")
        axes[2].set_yticks([0, 1, 2], ["Aucune", "Logiciel", "Analyseur"])
        axes[2].set_xlabel("Position dans le rejeu (échantillons)")
        axes[0].legend(loc="upper right", ncols=3)
        axes[1].legend(loc="upper right", ncols=3)
        _sauver(fig, dossier / f"{nom}.png")


def compromis_supervision(table, dossier):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = table["Multiplicateur de h"].drop_duplicates()
    rejeu = table.drop_duplicates("Multiplicateur de h")
    axes[0].plot(x, rejeu["Alarmes rejeu non perturbé"], "o-")
    axes[0].set_ylabel("Alarmes dans le rejeu non perturbé")
    for nom, bloc in table.groupby("Scénario", sort=False):
        delais = bloc["Délai (échantillons)"].astype(float)
        axes[1].plot(bloc["Multiplicateur de h"], delais, "o-", label=nom)
        for multiplicateur in bloc.loc[delais.isna(), "Multiplicateur de h"]:
            axes[1].annotate(f"{nom} : non détectée", (multiplicateur, 0),
                             xytext=(0, 14), textcoords="offset points", ha="center", fontsize=7)
    axes[1].set_ylabel("Délai sur scénario simulé (échantillons)")
    axes[1].legend()
    for axe in axes:
        axe.set_xticks(x, ["h/2", "h", "2h"])
        axe.grid(alpha=0.25)
    _sauver(fig, dossier / "compromis_seuils.png")


def robustesse_mlp(table, officiel, chemin):
    fig, axe = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axe.bar(table.index, table["RMSE (ppm)"], color="#175987", label="Graines de robustesse")
    axe.axhline(officiel, color="#b34d1b", linestyle="--", label="Graine officielle 42")
    axe.axhline(table["RMSE (ppm)"].mean(), color="#252525", linestyle=":", label="Moyenne des 5 graines")
    axe.set_xticks(table.index)
    axe.set(xlabel="Graine", ylabel="RMSE sur Validation (ppm)", title="Robustesse du MLP 14–5–1")
    axe.legend()
    axe.grid(axis="y", alpha=0.25)
    _sauver(fig, chemin)
