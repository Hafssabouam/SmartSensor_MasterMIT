
import matplotlib
matplotlib.use("Agg")  # Sauvegarde des figures sans ouvrir de fenetre

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf

import config as cfg


# Palette Okabe-Ito
NOIR, BLEU, ORANGE, GRIS = "#000000", "#0072B2", "#E69F00", "#999999"


def _charger():
    pred = pd.read_csv(cfg.RESULTS_DIR / "predictions.csv")
    choix = pd.read_csv(cfg.RESULTS_DIR / "choix_modele_validation.csv")
    return pred, choix


def _retenu(choix, cible):
    d = choix[(choix["Cible"] == cible) & (choix["Retenu"])]
    return d["Modele"].iloc[0]


def _sauver(fig, nom):
    chemin = cfg.FIGURES_DIR / nom
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figure :", chemin)


def fig_choix_modele(choix, cible):
    """RMSE de chaque modele sur la validation."""
    d = choix[choix["Cible"] == cible]
    couleurs = [BLEU if r else GRIS for r in d["Retenu"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    barres = ax.bar(d["Modele"], d["RMSE_validation"], color=couleurs)
    ax.bar_label(barres, fmt="%.3f")
    ax.set_ylabel("RMSE sur la validation")
    ax.set_title(f"Choix du modele - {cible}")
    _sauver(fig, f"choix_modele_{cible}.png")


def fig_suivi(pred, choix, cible):
    """Valeur reelle et predictions."""
    retenu = _retenu(choix, cible)
    d = pred[pred["Cible"] == cible]

    fig, ax = plt.subplots(figsize=(10, 4.5))

    reel = d[d["Modele"] == retenu].sort_values("Experiment")
    ax.plot(reel["Experiment"], reel["Valeur_reelle"], "o-",
            color=NOIR, label="reel", markersize=4, linewidth=1)

    couleurs = {cfg.REFERENCE: ORANGE, retenu: BLEU}
    for nom in dict.fromkeys([cfg.REFERENCE, retenu]):
        m = d[d["Modele"] == nom].sort_values("Experiment")
        ax.plot(m["Experiment"], m["Prediction"], "s--",
                color=couleurs[nom], label=nom, markersize=4, linewidth=1)

    fin_val = d[d["Bloc"] == "validation"]["Experiment"].max()
    debut_ctrl = d[d["Bloc"] == "controle"]["Experiment"].min()
    ax.axvline((fin_val + debut_ctrl) / 2, color=GRIS, linestyle=":")

    haut = d[["Valeur_reelle", "Prediction"]].to_numpy().max() * 1.2
    ax.set_ylim(top=haut)
    ax.text(fin_val, haut * 0.97, "validation", ha="right", va="top")
    ax.text(debut_ctrl, haut * 0.97, "controle", ha="left", va="top")

    ax.set_xlabel("Numero d'experience")
    ax.set_ylabel(cible)
    ax.set_title(f"Suivi - {cible}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    _sauver(fig, f"suivi_{cible}.png")


def fig_reel_vs_prediction(pred, choix, cible):
    """Prediction contre valeur reelle sur le controle."""
    retenu = _retenu(choix, cible)
    d = pred[(pred["Cible"] == cible) & (pred["Bloc"] == "controle")]

    fig, ax = plt.subplots(figsize=(5, 5))
    couleurs = {cfg.REFERENCE: ORANGE, retenu: BLEU}

    for nom in dict.fromkeys([cfg.REFERENCE, retenu]):
        m = d[d["Modele"] == nom]
        ax.scatter(m["Valeur_reelle"], m["Prediction"],
                   color=couleurs[nom], label=nom, s=30)

    lim = d[["Valeur_reelle", "Prediction"]].to_numpy().max() * 1.05
    ax.plot([0, lim], [0, lim], color=NOIR, linewidth=1)
    ax.set_xlabel("Valeur reelle")
    ax.set_ylabel("Prediction")
    ax.set_title(f"Controle - {cible}")
    ax.legend()
    _sauver(fig, f"reel_vs_prediction_{cible}.png")


def fig_residus(pred, choix, cible):
    """Analyse des residus sur le bloc de controle."""

    retenu = _retenu(choix, cible)

    d = pred[
        (pred["Cible"] == cible)
        & (pred["Bloc"] == "controle")
        & (pred["Modele"] == retenu)
    ].sort_values("Experiment")

    residus = d["Erreur"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. Residus selon les predictions
    axes[0, 0].scatter(d["Prediction"], residus)
    axes[0, 0].axhline(0, color=NOIR, linestyle="--")
    axes[0, 0].set_title("Residus vs predictions")
    axes[0, 0].set_xlabel("Predictions")
    axes[0, 0].set_ylabel("Residus")

    # 2. Histogramme
    axes[0, 1].hist(residus, bins=8, edgecolor=NOIR)
    axes[0, 1].set_title("Distribution des residus")
    axes[0, 1].set_xlabel("Residus")

    # 3. Autocorrelation
    if len(residus) >= 3:
        plot_acf(
            residus,
            ax=axes[1, 0],
            lags=min(5, len(residus) - 1),
            zero=False
        )
    axes[1, 0].set_title("Autocorrelation des residus")

    # 4. Residus temporels
    axes[1, 1].plot(d["Experiment"], residus, "o-")
    axes[1, 1].axhline(0, color=NOIR, linestyle="--")
    axes[1, 1].set_title("Residus temporels")
    axes[1, 1].set_xlabel("Experience")
    axes[1, 1].set_ylabel("Residus")

    fig.suptitle(f"Analyse des residus - {cible}")
    fig.tight_layout()

    _sauver(fig, f"residus_{cible}.png")


def generer_figures():
    cfg.creer_dossiers()
    pred, choix = _charger()

    for cible in cfg.CIBLES:
        fig_choix_modele(choix, cible)
        fig_suivi(pred, choix, cible)
        fig_reel_vs_prediction(pred, choix, cible)
        fig_residus(pred, choix, cible)


if __name__ == "__main__":
    generer_figures()
