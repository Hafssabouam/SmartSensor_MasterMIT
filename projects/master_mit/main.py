
import figures
import modeles
import supervision
import validation
import verifier

from config import creer_dossiers


def titre(texte):
    print("\n" + "=" * 60)
    print(texte)
    print("=" * 60)


def main():
    creer_dossiers()

    titre("ETAPE 1 : VERIFICATION DU DATASET")
    verifier.verifier_dataset()

    titre("ETAPE 2 : DECOUPAGE CHRONOLOGIQUE")
    validation.verifier_validation()

    titre("ETAPE 3 : MODELES, CHOIX SUR VALIDATION, VERDICT SUR CONTROLE")
    modeles.evaluer_modeles()

    titre("ETAPE 4 : FIGURES")
    figures.generer_figures()

    titre("ETAPE 5 : SUPERVISION (CUSUM)")
    supervision.generer_supervision()


if __name__ == "__main__":
    main()
