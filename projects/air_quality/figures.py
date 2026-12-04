"""Figures du rapport. Une fonction = une figure = un message. Style repris du tutoriel, chap. 11.2."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

BLEU, ORANGE, VERT, ROUGE, ENCRE, GRIS = "#2C6E9B", "#D98A2B", "#2E7D64", "#C0533B", "#102A43", "#8A96A3"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#E3E7EC", "font.size": 9, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def _sauver(fig, chemin):
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    return chemin


def exploration(X_brut, y_brut, colonnes, sorties, Ts_min, chemin):
    """Les données brutes telles que la station les livre : on voit les codes -200."""
    n = min(1500, len(X_brut))
    t = np.arange(n) * Ts_min / 60
    lignes = len(colonnes) + len(sorties)
    fig, axes = plt.subplots(lignes, 1, figsize=(9, 1.3 * lignes), sharex=True)
    for ax, c in zip(axes, colonnes):
        ax.plot(t, X_brut[c].iloc[:n], color=BLEU, lw=0.7)
        ax.set_ylabel(c, fontsize=7)
    for ax, s in zip(axes[len(colonnes):], sorties):
        ax.plot(t, y_brut[s].iloc[:n], color=ORANGE, lw=0.7)
        ax.set_ylabel(s, fontsize=7)
    axes[-1].set_xlabel("Temps (h)")
    axes[0].set_title("Historique brut : remarquez les valeurs -200 (analyseur ou capteur hors service)")
    return _sauver(fig, chemin)


def comparaison_detecteurs(x, m3, mh, chemin, nom=""):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    k = np.arange(len(x))
    ax.plot(k, x, color=GRIS, lw=0.6, label="signal")
    ax.scatter(k[m3], x[m3], s=18, facecolors="none", edgecolors=ORANGE, label="règle 3σ")
    ax.scatter(k[mh], x[mh], s=6, color=ROUGE, label="Hampel glissant")
    ax.set(title=f"Valeurs aberrantes détectées {nom}", xlabel="Échantillon")
    ax.legend(ncol=3, loc="upper right")
    return _sauver(fig, chemin)


def barres_correlation(series: dict, chemin, titre):
    """Une petite barre par régresseur et par gaz. series : {gaz: Series triée}."""
    fig, axes = plt.subplots(1, len(series), figsize=(11, 3), sharey=True)
    for ax, (g, s) in zip(np.atleast_1d(axes), series.items()):
        ax.bar(range(len(s)), s.values, color=BLEU)
        ax.set_xticks(range(len(s)), [i.replace("(k-0)", "") for i in s.index], rotation=70, ha="right", fontsize=6)
        ax.set_title(g)
    np.atleast_1d(axes)[0].set_ylabel("|corrélation|")
    fig.suptitle(titre, x=0.01, ha="left", fontsize=10, fontweight="bold")
    return _sauver(fig, chemin)


def correlation_croisee(courbes: dict, chemin):
    """Corrélation capteur principal(k-d) / gaz(k) : où tombe le maximum ?"""
    fig, ax = plt.subplots(figsize=(7, 3))
    for (nom, s), c in zip(courbes.items(), (BLEU, ORANGE, VERT, ROUGE)):
        ax.plot(s.index, s.values, marker="o", ms=3, color=c, label=nom)
    ax.set(title="Corrélation croisée : capteur principal(k-d) et gaz(k)", xlabel="retard d (heures)",
           ylabel="corrélation")
    ax.legend(ncol=2)
    return _sauver(fig, chemin)


def courbe_apprentissage(courbe, meilleure, chemin):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(np.arange(1, len(courbe) + 1), courbe, color=BLEU)
    ax.axvline(meilleure, color=ROUGE, ls="--", lw=1, label=f"meilleure époque : {meilleure}")
    ax.set(title="Erreur de validation au fil des époques", xlabel="Époque", ylabel="MSE (normalisée)",
           yscale="log")
    ax.legend()
    return _sauver(fig, chemin)


def choix_neurones(tableau: dict, chemin):
    """Courbe en U de l'erreur de validation selon le nombre de neurones cachés."""
    fig, ax = plt.subplots(figsize=(6, 2.8))
    h = list(tableau)
    ax.plot(h, [tableau[i] for i in h], marker="o", color=BLEU)
    ax.set(title="Choix du nombre de neurones (bloc de validation)", xlabel="neurones cachés",
           ylabel="erreur normalisée")
    return _sauver(fig, chemin)


def suivi(y_ref, preds: dict, Ts_min, gaz: list, unites: dict, chemin, n=500):
    """Un graphique par gaz : mesure de référence et estimations sur le bloc de contrôle."""
    n = min(n, len(y_ref))
    t = np.arange(n) * Ts_min / 60
    fig, axes = plt.subplots(len(gaz), 1, figsize=(9, 2.2 * len(gaz)), sharex=True)
    for i, (ax, g) in enumerate(zip(axes, gaz)):
        ax.plot(t, y_ref[:n, i], color=ENCRE, lw=1.4, label="Analyseur de référence")
        for (nom, p), c in zip(preds.items(), (ORANGE, BLEU, VERT)):
            ax.plot(t, p[:n, i], color=c, lw=1.0, label=nom)
        ax.set_ylabel(f"{g} ({unites[g]})", fontsize=8)
    axes[0].set_title("Suivi sur le bloc de contrôle (données jamais vues)")
    axes[0].legend(ncol=3, loc="upper right", fontsize=7)
    axes[-1].set_xlabel("Échantillons du bloc de contrôle (h, lignes valides mises bout à bout)")
    return _sauver(fig, chemin)


def quatre_plot(e, Ts_min, unite, chemin, nom=""):
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.5))
    ax[0, 0].plot(np.arange(len(e)) * Ts_min / 60, e, color=BLEU, lw=0.6)
    ax[0, 0].axhline(0, color=GRIS)
    ax[0, 0].set(title=f"Séquence : dérive ? {nom}", xlabel="Temps (h)", ylabel=f"résidu ({unite})")
    ax[0, 1].scatter(e[:-1], e[1:], s=3, color=BLEU, alpha=0.5)
    ax[0, 1].set(title="Retard 1 : mémoire ?", xlabel="e(k)", ylabel="e(k+1)")
    ax[1, 0].hist(e, bins=50, color=BLEU)
    ax[1, 0].set(title="Histogramme : centré, en cloche ?", xlabel="résidu")
    (qt, qe), (a, b, _) = stats.probplot(e)
    ax[1, 1].scatter(qt, qe, s=3, color=BLEU)
    ax[1, 1].plot(qt, a * qt + b, color=ENCRE, lw=1)
    ax[1, 1].set(title="Droite de Henry : normal ?", xlabel="quantiles théoriques")
    return _sauver(fig, chemin)


def supervision(t_h, y_sain, y_ana, publie, alarme, chemin, unite, sortie):
    """y_sain : mesure de l'analyseur avant injection de la panne (il n'y a pas de vérité terrain)."""
    fig, ax = plt.subplots(figsize=(9, 3.3))
    ax.plot(t_h, y_sain, color=ENCRE, lw=1.2, label="Analyseur sain (avant panne simulée)")
    ax.plot(t_h, y_ana, color=ORANGE, lw=0.9, label="Analyseur (pannes simulées)")
    ax.plot(t_h, publie, color=BLEU, lw=1.1, label="Valeur publiée")
    if alarme is not None:
        ax.axvline(t_h[alarme], color=ROUGE, ls="--", lw=1.2)
        ax.annotate("défaut déclaré", (t_h[alarme], ax.get_ylim()[1]), xytext=(4, -12),
                    textcoords="offset points", color=ROUGE, fontsize=8)
    ax.set(title=f"{sortie} : maintenance puis biais de l'analyseur, bascule sur le capteur logiciel",
           xlabel="Temps (h)", ylabel=f"{sortie} ({unite})")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    return _sauver(fig, chemin)
