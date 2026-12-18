# Mise à jour du suivi (rapprochement journal / observations, métriques, alertes), à planifier chaque jour.
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import live, monitoring  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]


def main() -> None:
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--journal", default=str(RACINE / "logs" / "previsions.jsonl"))
    parseur.add_argument("--sortie", default=str(RACINE / "monitoring" / "donnees"))
    parseur.add_argument("--models", default=str(RACINE / "models"))
    args = parseur.parse_args()

    models = Path(args.models)
    reference = json.loads((models / "reference_monitoring.json").read_text(encoding="utf-8"))
    seuils = json.loads((models / "seuils_monitoring.json").read_text(encoding="utf-8"))
    observations = live.heures_completes(live.telecharger_conso_recente(limite=-1))
    print(monitoring.actualiser(args.journal, observations, reference, seuils, args.sortie))


if __name__ == "__main__":
    main()
