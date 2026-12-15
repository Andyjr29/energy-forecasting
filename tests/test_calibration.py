# Tests de la calibration conforme : scores, quantile, application et couverture.
import numpy as np
import polars as pl
import pytest

from src.calibration import appliquer_decalage, decalage_conforme, scores_cqr


def test_scores_cqr_valeurs_connues():
    df = pl.DataFrame(
        {
            "y": [10.0, 20.0, 30.0],
            "p10": [9.0, 22.0, 25.0],
            "p50": [10.0, 21.0, 28.0],
            "p90": [11.0, 24.0, 29.0],
        }
    )
    scores = scores_cqr(df)
    # dedans : max(9-10, 10-11) = -1 ; sous la borne : max(22-20, 20-24) = 2 ; au-dessus : max(25-30, 30-29) = 1
    assert scores.tolist() == [-1.0, 2.0, 1.0]
    assert scores_cqr(df, relatif=True).tolist() == pytest.approx([-0.1, 2 / 21, 1 / 28])


def test_decalage_conforme_rang():
    scores = np.arange(1.0, 11.0)
    # n = 10, rang = ceil(11 * 0.8) = 9
    assert decalage_conforme(scores, 0.8) == 9.0


def test_application_et_ordre_des_bornes():
    df = pl.DataFrame({"p10": [90.0], "p50": [100.0], "p90": [110.0]})
    large = appliquer_decalage(df, 5.0)
    assert large["p10_cal"][0] == 85.0 and large["p90_cal"][0] == 115.0
    etroit = appliquer_decalage(df, -50.0)
    assert etroit["p10_cal"][0] <= 100.0 <= etroit["p90_cal"][0]
    rel = appliquer_decalage(df, 0.1, relatif=True)
    assert rel["p10_cal"][0] == pytest.approx(80.0) and rel["p90_cal"][0] == pytest.approx(120.0)


def test_couverture_apres_calibration():
    rng = np.random.default_rng(0)

    def jeu(n):
        y = 100 + rng.normal(0, 10, n)
        return pl.DataFrame(
            {"y": y, "p10": np.full(n, 95.0), "p50": np.full(n, 100.0), "p90": np.full(n, 105.0)}
        )

    calib, test = jeu(3000), jeu(20000)
    q = decalage_conforme(scores_cqr(calib), 0.8)
    cal = appliquer_decalage(test, q)
    couverture = cal.select(
        ((pl.col("y") >= pl.col("p10_cal")) & (pl.col("y") <= pl.col("p90_cal"))).mean()
    ).item()
    assert couverture == pytest.approx(0.8, abs=0.02)
