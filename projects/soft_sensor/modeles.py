"""Référence linéaire par moindres carrés (chapitre 7 du tutoriel)."""

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class Lineaire:
    """Modèle affine, avec la constante stockée au premier rang."""

    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), np.asarray(X, dtype=float)]
        self.coef, _, self.rang, _ = np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), np.asarray(X, dtype=float)] @ self.coef

    @property
    def n_parametres(self):
        return self.coef.size


class MLP:
    """MLP à une couche cachée avec arrêt anticipé sur la validation fournie."""

    def __init__(self, cachees=10, graine=42, epoques_max=400, patience=40):
        self.cachees = cachees
        self.graine = graine
        self.epoques_max = epoques_max
        self.patience = patience
        self.seuil_patience = 1e-5

    def fit(self, X_a, y_a, X_v, y_v):
        A = np.asarray(X_a, dtype=float)
        V = np.asarray(X_v, dtype=float)
        ya = np.asarray(y_a, dtype=float).reshape(-1, 1)
        yv = np.asarray(y_v, dtype=float).reshape(-1, 1)
        self.sx = StandardScaler().fit(A)
        self.sy = StandardScaler().fit(ya)
        A, V = self.sx.transform(A), self.sx.transform(V)
        ya, yv = self.sy.transform(ya).ravel(), self.sy.transform(yv).ravel()

        self.reseau = MLPRegressor(
            hidden_layer_sizes=(self.cachees,), activation="tanh", solver="adam",
            learning_rate_init=0.004, batch_size=64, alpha=1e-4,
            early_stopping=False, random_state=self.graine,
        )
        self.historique = []
        meilleur = reference_patience = np.inf
        attente = 0
        for epoque in range(1, self.epoques_max + 1):
            self.reseau.partial_fit(A, ya)
            erreur_train = np.square(self.reseau.predict(A) - ya).mean()
            erreur_val = np.square(self.reseau.predict(V) - yv).mean()
            self.historique.append((erreur_train, erreur_val))
            if erreur_val < meilleur:
                meilleur = erreur_val
                self.meilleure_epoque = epoque
                poids = [w.copy() for w in self.reseau.coefs_]
                biais = [b.copy() for b in self.reseau.intercepts_]
            # La tolérance du tutoriel gouverne la patience. Le minimum exact
            # reste sauvegardé, même si le gain est inférieur à cette tolérance.
            if erreur_val < reference_patience - self.seuil_patience:
                reference_patience = erreur_val
                attente = 0
            else:
                attente += 1
                if attente >= self.patience:
                    break
        self.reseau.coefs_, self.reseau.intercepts_ = poids, biais
        return self

    def predict(self, X):
        valeurs = self.reseau.predict(self.sx.transform(np.asarray(X, dtype=float)))
        return self.sy.inverse_transform(valeurs.reshape(-1, 1)).ravel()

    @property
    def n_parametres(self):
        return sum(p.size for p in (*self.reseau.coefs_, *self.reseau.intercepts_))
