# Tests du cadre de validation : plis, découpage sans fuite, métriques.
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from src.backtest import decouper, evaluer_par_pli, generer_plis, metriques

FIN = datetime(2024, 8, 31, 21, tzinfo=UTC)


def jeu(n_heures: int = 5 * 365 * 24) -> pl.DataFrame:
    debut = datetime(2020, 1, 1, tzinfo=UTC)
    ts = [debut + timedelta(hours=i) for i in range(n_heures)]
    return pl.DataFrame(
        {"ts_utc": ts, "y": [100.0 + i % 50 for i in range(n_heures)]}
    ).with_columns(pl.col("y").shift(24).alias("pred"), pl.lit(False).alias("conso_interpolee"))


def test_plis_contigus_et_ordonnes():
    plis = generer_plis(2021, 2024, FIN)
    assert [p.nom for p in plis] == ["2021", "2022", "2023", "2024"]
    for a, b in zip(plis, plis[1:], strict=False):
        assert a.fin_test == b.debut_test
    assert plis[-1].fin_test == FIN + timedelta(hours=1)


@pytest.mark.parametrize("horizon", [1, 24])
def test_decoupage_sans_recouvrement(horizon):
    donnees = jeu()
    for pli in generer_plis(2021, 2024, FIN):
        train, test = decouper(donnees, pli, horizon)
        assert train["ts_utc"].max() < test["ts_utc"].min()
        # la dernière cible d'entraînement est connue à la première origine du test
        assert train["ts_utc"].max() <= test["ts_utc"].min() - timedelta(hours=horizon)
        assert test["ts_utc"].min() == pli.debut_test


def test_metriques_valeurs_connues():
    df = pl.DataFrame({"y": [100.0, 200.0], "p": [110.0, 180.0]})
    m = metriques(df, "p")
    assert m["mape_pct"] == pytest.approx(10.0)
    assert m["mae_mw"] == pytest.approx(15.0)
    assert m["rmse_mw"] == pytest.approx(250**0.5)
    assert m["n"] == 2


def test_evaluation_prevision_parfaite():
    donnees = jeu().with_columns(pl.col("y").alias("pred"))
    res = evaluer_par_pli(donnees, generer_plis(2021, 2022, FIN), 1, "pred")
    assert res["mape_pct"].to_list() == [0.0, 0.0]


def test_pinball_et_intervalle():
    from src.backtest import perte_pinball, qualite_intervalle

    df = pl.DataFrame(
        {"y": [100.0, 200.0], "p": [90.0, 220.0], "lo": [95.0, 205.0], "hi": [105.0, 215.0]}
    )
    # tau = 0.9 : erreur +10 -> 9 ; erreur -20 -> (0.9 - 1) * -20 = 2 ; moyenne = 5.5
    assert perte_pinball(df, "p", 0.9) == pytest.approx(5.5)
    q = qualite_intervalle(df, "lo", "hi")
    assert q["couverture"] == pytest.approx(0.5)
    assert q["largeur_rel_pct"] == pytest.approx((10 / 100 + 10 / 200) / 2 * 100)
