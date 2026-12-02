
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "data" / "raw" / "undermodilation.csv"


def verifier_dataset():
    df = pd.read_csv(DATASET)

    print("=== INFORMATIONS GENERALES ===")
    print("Dimensions :", df.shape)

    print("\n=== QUALITE DES DONNEES ===")
    print("Valeurs manquantes :", df.isna().sum().sum())
    print("Lignes dupliquees :", df.duplicated().sum())

    valeurs_inf = (
        df.select_dtypes(include="number")
        .isin([float("inf"), float("-inf")])
        .sum()
        .sum()
    )
    print("Valeurs infinies :", valeurs_inf)

    print("\n=== REPARTITION DES BATCHS ===")
    print(df.groupby("batch").size())

    print("\n=== STATISTIQUES DES CAPTEURS ===")
    colonnes = [f"S{i}_max" for i in range(1, 17)]
    print(df[colonnes].describe().round(3))


if __name__ == "__main__":
    verifier_dataset()
