from pathlib import Path
import subprocess
import sys

ETAPES = [
    ("Configuration", "import config"),
    ("Pretraitement", "import pretraitement"),
    ("Regresseurs", "import regresseurs"),
    ("Validation", "import validation"),
    ("Modelisation", "import modeles"),
    ("Figures", "import figures"),
    ("Supervision", "import supervision"),
]

print("=== VERIFICATION DU PROJET ===")

for nom, module in ETAPES:
    resultat = subprocess.run(
        [sys.executable, "-c", module],
        capture_output=True,
        text=True
    )

    if resultat.returncode == 0:
        print(f"[OK] {nom}")
    else:
        print(f"[ERREUR] {nom}")
        print(resultat.stderr)

print("\n=== FIN DE VERIFICATION ===")