
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from config import RANDOM_STATE


def creer_mlp(architecture, random_state=RANDOM_STATE):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=architecture,
            max_iter=5000,
            random_state=random_state
        )
    )


def creer_regresseurs(random_state=RANDOM_STATE):
    return {
        "Linear Regression": make_pipeline(
            StandardScaler(),
            LinearRegression()
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=random_state
        )
    }
