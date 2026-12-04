
import json
import subprocess
import sys
from pathlib import Path

from config import GAZ, GRAINES_GROUPE

lignes = ["# Robustesse sur les graines du groupe", "",
          "| Graine | Gaz | R | RMSE | biais | Critères de précision | Fausse alarme | Biais détecté en (h) | Verdict |",
          "|---|---|---:|---:|---:|---|---|---:|---|"]
for graine in GRAINES_GROUPE:
    subprocess.run([sys.executable, "main.py", "--graine", str(graine)], check=True, capture_output=True)
    m = json.loads((Path("resultats") / f"qualite_air_graine_{graine}" / "metriques.json").read_text(encoding="utf-8"))
    for g in GAZ:
        ret = m["mlp"][g] if m["retenu"] == "MLP" else m["lineaire"][g]
        crit = m["criteres"][g]
        ok_prec = sum(c["ok"] for c in crit)
        sup = m["supervision"][g]
        lignes.append(f"| {graine} | {g} | {ret['R']:.3f} | {ret['RMSE']:.4g} | {ret['biais']:.3g} | "
                      f"{ok_prec}/{len(crit)} | {'oui' if sup['fausse_alarme_nominal'] is not None else 'non'} | "
                      f"{sup['pannes']['biais']['delai_ech']} | {'VALIDÉ' if m['valide_par_gaz'][g] else 'NON VALIDÉ'} |")
Path("resultats").mkdir(exist_ok=True)
Path("resultats/campagne.md").write_text("\n".join(lignes), encoding="utf-8")
print("\n".join(lignes))
