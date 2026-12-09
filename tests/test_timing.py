import numpy as np
import pandas as pd

from mdt import timing as T
from tests.helpers import series


def _fc(es):
    """A forecast frame with only the column risk_targeting reads."""
    return pd.DataFrame({"es05": es})


def test_constant_forecast_is_buy_and_hold():
    r = series(np.random.default_rng(0).normal(0.0003, 0.01, 1500))
    out, wealth = T.risk_targeting(r, {"flat": _fc(pd.Series(-0.02, index=r.index))}, n_boot=50)
    m, bh = out[out["model"] == "flat"].iloc[0], out[out["model"] == "Buy and hold"].iloc[0]
    assert abs(m["avg_exposure"] - 1) < 1e-12 and m["turnover_per_year"] == 0
    assert abs(m["sharpe"] - bh["sharpe"]) < 1e-9 and abs(m["alpha_ann"]) < 1e-9
    assert np.allclose(wealth["flat"], wealth["Buy and hold"])


def test_exposure_uses_only_the_past_and_respects_the_cap():
    rng = np.random.default_rng(1)
    es = pd.Series(-np.abs(rng.normal(0.02, 0.01, 1200)) - 0.002, index=series(np.zeros(1200)).index)
    w = T.exposure(es)
    assert w.iloc[:T.WARMUP].isna().all() and w.iloc[T.WARMUP:].notna().all()
    assert w.max() <= T.CAP + 1e-12
    cut = 800
    es2 = es.copy()
    es2.iloc[cut:] *= 5                       # change the future
    assert np.allclose(T.exposure(es2).iloc[T.WARMUP:cut], w.iloc[T.WARMUP:cut])
    # the scale for day t is the median of forecasts strictly before t
    t = 600
    assert abs(w.iloc[t] - min(T.CAP, es.abs().iloc[:t].median() / abs(es.iloc[t]))) < 1e-12


def test_a_correct_volatility_forecast_earns_alpha_when_the_mean_is_constant():
    """Known answer: constant expected return and persistent, known volatility. Scaling by
    1/volatility must raise the Sharpe ratio; scaling by noise must not."""
    rng = np.random.default_rng(2)
    n = 12000
    logv = np.empty(n)
    logv[0] = 0.0
    for i in range(1, n):
        logv[i] = 0.98 * logv[i - 1] + 0.15 * rng.standard_normal()
    sigma = 0.01 * np.exp(logv)
    r = series(0.0004 + sigma * rng.standard_normal(n))
    truth = _fc(pd.Series(-2.06 * sigma, index=r.index))
    noise = _fc(pd.Series(-2.06 * 0.01 * np.exp(rng.normal(0, 0.5, n)), index=r.index))
    out, _ = T.risk_targeting(r, {"truth": truth, "noise": noise}, n_boot=300, cost_bp=0.0)
    a, b = out[out["model"] == "truth"].iloc[0], out[out["model"] == "noise"].iloc[0]
    assert a["sharpe_diff"] > 0.1 and a["alpha_t"] > 2 and a["sharpe_diff_p"] < 0.05
    assert abs(b["alpha_t"]) < 2.5 and b["sharpe_diff_p"] > 0.01
    assert a["ann_vol"] < out[out["model"] == "Buy and hold"].iloc[0]["ann_vol"]


def test_costs_reduce_the_net_sharpe():
    rng = np.random.default_rng(3)
    r = series(rng.normal(0.0003, 0.01, 2000))
    es = _fc(pd.Series(-0.02 * np.exp(rng.normal(0, 0.3, 2000)), index=r.index))
    free, _ = T.risk_targeting(r, {"m": es}, n_boot=20, cost_bp=0.0)
    paid, _ = T.risk_targeting(r, {"m": es}, n_boot=20, cost_bp=10.0)
    assert paid.iloc[1]["sharpe"] < free.iloc[1]["sharpe"]
    assert abs(free.iloc[1]["sharpe"] - free.iloc[1]["sharpe_gross"]) < 1e-12
