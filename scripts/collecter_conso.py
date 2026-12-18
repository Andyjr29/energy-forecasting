# Archive quotidienne de la consommation horaire (jeu temps réel ODRÉ), à planifier une fois par jour.
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import collecte, live  # noqa: E402


def main() -> None:
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument(
        "--stock", default="data/conso_horaire_tr.parquet", help="Fichier Parquet du stock"
    )
    args = parseur.parse_args()

    brut = live.telecharger_conso_recente(limite=-1)
    resume = collecte.mettre_a_jour_stock(args.stock, live.heures_completes(brut))
    print(resume)


if __name__ == "__main__":
    main()
