"""H6: do the risk forecasts have economic value?

A forecast can pass every statistical test and still be useless for a decision. The
decision tested here is the simplest one a risk forecast supports: hold less of the
index when the forecast says tomorrow is dangerous and more when it says tomorrow is
calm (risk targeting; Moreira and Muir, 2017).

Everything below was fixed before the rule was run on real data:

* Exposure for day t is ``w_t = min(CAP, target_t / |ES05_t|)``. ``ES05_t`` is the model's
  95% expected shortfall for day t, which uses returns up to t-1. ``target_t`` is the
  median of the same model's ``|ES05|`` over days before t, so the scale also uses the
  past only and average exposure is close to one.
* The first position is taken after ``WARMUP`` forecast days. Exposure is capped at ``CAP``.
* Trading costs ``COST_BP`` basis points per unit of exposure changed.
* The primary model is ``PRIMARY`` (the only model that passed the 99% calibration tests
  in both markets). The other models are reported beside it as a specification check.
* The test is one-sided in spirit but reported two-sided: the alpha of the managed
  return on the buy-and-hold return (Newey-West), and the Sharpe-ratio difference with a
  moving-block bootstrap. Both halves of the sample are shown separately.

Returns are index price returns: no dividends and no interest on the cash held when
exposure is below one (or paid when it is above one). With average exposure near one
the two omissions roughly offset, but the Sharpe ratios are not excess-return Sharpe ratios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .hypotheses import _moving_block_indices

CAP = 2.0
WARMUP = 250
COST_BP = 2.0
PRIMARY = "GJR-skew-t"
ANNUAL = 252


def exposure(es: pd.Series, cap: float = CAP, warmup: int = WARMUP) -> pd.Series:
    """Target exposure for each day, known the evening before. NaN during the warm-up."""
    risk = es.abs()
    target = risk.expanding(min_periods=warmup).median().shift(1)
    return (target / risk).clip(upper=cap)


def _ols_alpha_hac(y: np.ndarray, x: np.ndarray, lag: int | None = None) -> tuple[float, float, float]:
    """OLS of y on [1, x]; returns (alpha, beta, Newey-West t-statistic of alpha)."""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    g = X * (y - X @ b)[:, None]
    if lag is None:
        lag = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    S = g.T @ g
    for L in range(1, min(lag, n - 1) + 1):
        w = 1.0 - L / (lag + 1.0)
        G = g[L:].T @ g[:-L]
        S += w * (G + G.T)
    V = xtx_inv @ S @ xtx_inv
    se = float(np.sqrt(max(V[0, 0], 0.0)))
    return float(b[0]), float(b[1]), (float(b[0] / se) if se > 0 else 0.0)


def _sharpe(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(ANNUAL)) if sd > 0 else float("nan")


def _max_drawdown(x: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + x)
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def _sharpe_diff_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int, block: int, seed: int):
    """Sharpe(a) - Sharpe(b) with a paired moving-block bootstrap: (difference, 95% low, 95% high, p)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    obs = _sharpe(a) - _sharpe(b)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = _moving_block_indices(n, block, rng)
        draws[i] = _sharpe(a[idx]) - _sharpe(b[idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = float(2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return obs, float(lo), float(hi), min(p, 1.0)


def risk_targeting(r: pd.Series, forecasts: dict[str, pd.DataFrame], cap: float = CAP,
                   warmup: int = WARMUP, cost_bp: float = COST_BP, n_boot: int = 2000,
                   block: int = 63, seed: int = 11) -> tuple[pd.DataFrame, dict]:
    """Risk-targeted index exposure driven by each model's ES forecast.

    Returns (one row per model plus a buy-and-hold row, {model: cumulative-wealth series}).
    Every model is evaluated on the same days: those on which all models have an exposure.
    """
    idx = next(iter(forecasts.values())).index
    W = pd.DataFrame({name: exposure(f["es05"], cap, warmup) for name, f in forecasts.items()},
                     index=idx).dropna()
    simple = np.expm1(r.loc[W.index].to_numpy())
    n = len(simple)
    half = n // 2
    rows = [{"model": "Buy and hold", "primary": False, "days": n, "start": str(W.index[0].date()),
             "end": str(W.index[-1].date()), "avg_exposure": 1.0, "turnover_per_year": 0.0,
             "ann_return": float(simple.mean() * ANNUAL),
             "ann_vol": float(simple.std(ddof=1) * np.sqrt(ANNUAL)), "sharpe": _sharpe(simple),
             "max_drawdown": _max_drawdown(simple), "worst_day": float(simple.min()),
             "q01_day": float(np.quantile(simple, 0.01))}]
    wealth = {"Buy and hold": pd.Series(np.cumprod(1 + simple), index=W.index)}
    for k, name in enumerate(W.columns):
        w = W[name].to_numpy()
        trade = np.abs(np.diff(w, prepend=w[0]))
        net = w * simple - cost_bp * 1e-4 * trade
        alpha, beta, t_alpha = _ols_alpha_hac(net, simple)
        d, lo, hi, p = _sharpe_diff_bootstrap(net, simple, n_boot, block, seed + k)
        rows.append({
            "model": name, "primary": name == PRIMARY, "days": n, "start": rows[0]["start"],
            "end": rows[0]["end"], "avg_exposure": float(w.mean()),
            "turnover_per_year": float(trade.mean() * ANNUAL),
            "ann_return": float(net.mean() * ANNUAL),
            "ann_vol": float(net.std(ddof=1) * np.sqrt(ANNUAL)), "sharpe": _sharpe(net),
            "sharpe_gross": _sharpe(w * simple),
            "max_drawdown": _max_drawdown(net), "worst_day": float(net.min()),
            "q01_day": float(np.quantile(net, 0.01)),
            "alpha_ann": alpha * ANNUAL, "beta": beta, "alpha_t": t_alpha,
            "alpha_p": float(2 * stats.norm.sf(abs(t_alpha))),
            "sharpe_diff": d, "sharpe_diff_lo": lo, "sharpe_diff_hi": hi, "sharpe_diff_p": p,
            "sharpe_diff_first_half": _sharpe(net[:half]) - _sharpe(simple[:half]),
            "sharpe_diff_second_half": _sharpe(net[half:]) - _sharpe(simple[half:]),
        })
        wealth[name] = pd.Series(np.cumprod(1 + net), index=W.index)
    out = pd.DataFrame(rows)
    out.insert(1, "cap", cap)
    out.insert(2, "cost_bp", cost_bp)
    return out, wealth
