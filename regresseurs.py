
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor


def creer_regresseurs():
    """Cree les modeles de regression."""

    modeles = {
        "Linear Regression": make_pipeline(
            StandardScaler(),
            LinearRegression()
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=42
        ),

        "MLP Regressor": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(32, 16),
                max_iter=2000,
                early_stopping=False,
                random_state=42
            )
        )
    }

    return modeles
