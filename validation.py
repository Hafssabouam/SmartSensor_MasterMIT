
from sklearn.model_selection import LeaveOneGroupOut

from pretraitement import preparer_dataset


def creer_folds(X, y, meta):
    """Cree une validation en laissant un batch de cote."""

    groupes = meta["batch"]

    logo = LeaveOneGroupOut()

    return logo.split(X, y, groups=groupes)


def verifier_validation():
    """Verifie la repartition Train/Test pour chaque fold."""

    X, y, meta = preparer_dataset()

    folds = creer_folds(X, y, meta)

    print("\n=== VALIDATION LEAVE-ONE-BATCH-OUT ===")

    for numero, (train_idx, test_idx) in enumerate(folds, start=1):

        batch_test = meta.iloc[test_idx]["batch"].unique()

        print(f"\nFold {numero}")
        print("Batch de test :", batch_test[0])
        print("Nombre de lignes Train :", len(train_idx))
        print("Nombre de lignes Test :", len(test_idx))


if __name__ == "__main__":
    verifier_validation()
