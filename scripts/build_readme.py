"""Write README.md from results/summary.json so every number in it traces to a file.

    python scripts/build_readme.py [--summary results/summary.json] [--out README.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = "https://japark22.github.io/market-distribution-tests/"
REPO = "https://github.com/japark22/market-distribution-tests"


def p(x):
    if x is None:
        return "n/a"
    return "<0.0001" if x < 1e-4 else f"{x:.4f}"


def peq(x):
    """'p = 0.0123' or 'p < 0.0001'."""
    return "p < 0.0001" if x is not None and x < 1e-4 else f"p = {p(x)}"


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def fig(name, alt):
    return (f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="figures/{name}-dark.png">\n'
            f'  <img src="figures/{name}.png" alt="{alt}" width="100%">\n</picture>')


LADDER = [  # model, what it adds over the rung before
    ("Normal", "baseline: Normal fitted to the last 1000 days"),
    ("Student-t", "fat tails (shape)"),
    ("Hist. sim.", "no shape assumption (last 250 days)"),
    ("GARCH-N", "volatility clustering (timing)"),
    ("GARCH-t", "clustering + fat tails"),
    ("GJR-skew-t", "clustering + fat tails + asymmetry (bad news raises volatility more; heavier left tail)"),
    ("GJR-FHS", "challenger: same GJR dynamics, but shocks drawn from the empirical residuals instead of a skewed-t"),
]


def var_pass(m, model, alpha=0.01):
    r = next(x for x in m["var"] if x["model"] == model and x["alpha"] == alpha)
    return r["kupiec_p"] > 0.05 and r["christoffersen_p"] > 0.05


def calibrated(m, model):
    """Passes the 99% VaR coverage and independence tests and Berkowitz on the full PIT."""
    pit = next(x for x in m["pit"] if x["model"] == model)
    return var_pass(m, model) and pit["berkowitz_p"] > 0.05


def verdicts(m):
    h1, h2, h3 = m["h1"], m["h2"], m["h3"]
    h4 = m["h4"]["raw"][str(m["h4"]["threshold_k"])]
    out = {}
    out["H1"] = "rejected" if h1["jb_p"] < 0.05 else "not rejected"
    if h2["aic_t"] < h2["aic_normal"]:
        out["H2"] = "shape yes, timing no" if not var_pass(m, "Student-t") else "holds"
    else:
        out["H2"] = "rejected"
    if h3["markov_p"] > 0.05 and h3["runs_p"] > 0.05:
        out["H3"] = "memoryless (but biased toward up days)" if h3["binom_p_vs_half"] < 0.05 else "holds"
    elif abs(h3["acf_sign"][0]) < 0.05:
        out["H3"] = "rejected, but the memory is tiny"
    else:
        out["H3"] = "rejected"
    if h4["dispersion_p"] < 0.05:
        out["H4"] = ("rejected; clustering explains it" if m["h4"]["garch_filtered"]["dispersion"] < 1.5
                     else "rejected")
    else:
        out["H4"] = "not rejected"
    ok = [name for name, _ in LADDER if calibrated(m, name)]
    out["H5"] = ("calibrated: " + ", ".join(ok)) if ok else "no model calibrated"
    if m.get("timing"):
        t = next(x for x in m["timing"] if x["primary"])
        bh = next(x for x in m["timing"] if x["model"] == "Buy and hold")
        safer = t["worst_day"] > bh["worst_day"] and t["q01_day"] > bh["q01_day"]
        if t["alpha_p"] < 0.05 and t["sharpe_diff_p"] < 0.05 and t["alpha_ann"] > 0:
            out["H6"] = "holds"
        elif t["alpha_p"] < 0.05 and t["alpha_ann"] > 0:
            out["H6"] = "alpha yes, Sharpe gain not significant"
        else:
            out["H6"] = "no alpha; smaller tail losses" if safer else "rejected"
    return out


def build(s: dict) -> str:
    mk = s["markets"]
    codes = list(mk)
    names = {"SPX": "S&P 500", "KOSPI": "KOSPI"}
    V = {c: verdicts(mk[c]) for c in codes}
    st = s["settings"]

    def row(label, test, f, h):
        cells = " | ".join(f"{f(mk[c])}<br>**{V[c][h]}**" for c in codes)
        return f"| {label} | {test} | {cells} |"

    def v99(m, model):
        return next(r for r in m["var"] if r["model"] == model and r["alpha"] == 0.01)

    def pitm(m, model):
        return next(r for r in m["pit"] if r["model"] == model)

    head = " | ".join(f"{names.get(c, c)} ({mk[c]['h1']['start'][:4]}–{mk[c]['h1']['end'][:4]}, "
                      f"{mk[c]['h1']['n']:,} days)" for c in codes)
    k = str(s["markets"][codes[0]]["h4"]["threshold_k"])
    glance = "\n".join([
        f"| Hypothesis | Test | {head} |",
        "|---|---|" + "---|" * len(codes),
        row("**H1 Normal**: daily returns are Normal", "Jarque-Bera, tail counts",
            lambda m: f"excess kurtosis {m['h1']['excess_kurtosis']:.1f}; "
                      f"{m['h1']['tails'][1]['observed']} days beyond 4σ vs "
                      f"{m['h1']['tails'][1]['expected_normal']:.1f} expected", "H1"),
        row("**H2 Student-t**: a fat-tailed t fits instead", "MLE ν, AIC, VaR clustering",
            lambda m: f"ν = {m['h2']['nu']:.1f}; AIC favours t by {m['h2']['aic_normal'] - m['h2']['aic_t']:,.0f}; "
                      f"static-t 99% VaR breaches {pct(v99(m, 'Student-t')['rate'])} of days, clustered "
                      f"(Christoffersen {peq(v99(m, 'Student-t')['christoffersen_p'])})",
            "H2"),
        row("**H3 Bernoulli**: up/down is a memoryless coin", "runs test, Markov χ²",
            lambda m: f"P(up after up) {m['h3']['p_up_after_up']:.3f} vs after down "
                      f"{m['h3']['p_up_after_down']:.3f}; Markov {peq(m['h3']['markov_p'])}", "H3"),
        row(f"**H4 Poisson**: >{k}σ days arrive independently", "dispersion test on monthly counts",
            lambda m: f"variance ÷ mean = {m['h4']['raw'][k]['dispersion']:.2f} (Poisson: 1); "
                      f"after GARCH-t filtering {m['h4']['garch_filtered']['dispersion']:.2f}", "H4"),
        row("**H5 Uniform**: forecast PITs are U(0,1)", "Berkowitz + 99% VaR coverage and independence",
            lambda m: f"GJR-skew-t: {v99(m, 'GJR-skew-t')['violations']} breaches vs "
                      f"{v99(m, 'GJR-skew-t')['expected']:.0f} expected, Berkowitz "
                      f"{peq(pitm(m, 'GJR-skew-t')['berkowitz_p'])}", "H5"),
    ] + ([
        row("**H6 Economic value**: scaling exposure by the forecast beats buy and hold",
            "alpha (Newey-West), Sharpe difference (block bootstrap)",
            lambda m: (lambda t, bh: f"Sharpe {t['sharpe']:.2f} vs {bh['sharpe']:.2f}; alpha "
                                     f"{t['alpha_ann'] * 100:+.1f}%/yr (t {t['alpha_t']:+.2f}); worst day "
                                     f"{pct(t['worst_day'], 1)} vs {pct(bh['worst_day'], 1)}")(
                next(x for x in m["timing"] if x["primary"]),
                next(x for x in m["timing"] if x["model"] == "Buy and hold")), "H6"),
    ] if all(mk[c].get("timing") for c in codes) else []))

    var_rows = []
    for c in codes:
        for r in mk[c]["var"]:
            if r["alpha"] != 0.01:
                continue
            var_rows.append(f"| {names.get(c, c)} | {r['model']} | {r['violations']} | {r['expected']:.0f} | "
                            f"{pct(r['rate'])} | {p(r['kupiec_p'])} | {p(r['christoffersen_p'])} |")
    pit_rows = []
    for c in codes:
        for r in mk[c]["pit"]:
            pit_rows.append(f"| {names.get(c, c)} | {r['model']} | {r['ks_stat']:.4f} | {p(r['berkowitz_p'])} | "
                            f"{pct(r['below_1pct'])} | {pct(r['above_99pct'])} |")

    def h1_line(c):
        h = mk[c]["h1"]
        yrs = h["worst_normal_wait_years"]
        wait = f"{yrs:.1e} years" if yrs and yrs > 1e4 else (f"{yrs:,.0f} years" if yrs else "never")
        return (f"- **{names.get(c, c)}**: worst day {h['worst_date']} at {h['worst_simple_return'] * 100:+.1f}% "
                f"(z = {h['worst_z']:.1f}); best day {h['best_date']} at {h['best_simple_return'] * 100:+.1f}%. "
                f"Under a Normal, a day as bad as the worst should come once every {wait}. "
                f"Excess kurtosis falls from {h['aggregation'][0]['excess_kurtosis']:.1f} (daily) to "
                f"{h['aggregation'][1]['excess_kurtosis']:.1f} (weekly) and "
                f"{h['aggregation'][2]['excess_kurtosis']:.1f} (monthly).")

    def h3_line(c):
        h = mk[c]["h3"]
        return (f"- **{names.get(c, c)}**: lag-1 autocorrelation of the sign is {h['acf_sign'][0]:+.3f}; "
                f"of the absolute return it is {h['acf_abs'][0]:+.3f}. Ljung-Box(10) p-value: "
                f"sign {p(h['ljung_box10_sign_p'])}, size {p(h['ljung_box10_abs_p'])}.")

    def h4_line(c):
        h = mk[c]["h4"]
        raw, oos, f = h["raw"][k], h["raw_oos_window"], h["garch_filtered"]
        return (f"- **{names.get(c, c)}**: {raw['events']} days beyond {k}σ across {raw['months']} months. "
                f"Months with none: {pct(raw['zero_months_observed'], 0)} observed vs "
                f"{pct(raw['zero_months_poisson'], 0)} under Poisson. Busiest month: {raw['max_month']} days "
                f"(Poisson probability of that many or more: {raw['p_max_or_more_poisson']:.1e}). "
                f"On the out-of-sample window the dispersion is {oos['dispersion']:.2f} for raw σ-events and "
                f"{f['dispersion']:.2f} for GARCH-t tail events (p = {p(f['dispersion_p'])}).")

    sens = []
    for c in codes:
        r = mk[c]["h4"]["raw"]
        sens.append(f"{names.get(c, c)}: " + ", ".join(f"{kk}σ → {v['dispersion']:.2f}" for kk, v in r.items()))

    a, b = codes[0], codes[-1]
    A, B = mk[a], mk[b]
    t4 = A["h1"]["tails"][1]
    ok_all = [name for name, _ in LADDER if all(calibrated(mk[c], name) for c in codes)]
    va = {m_: v99(A, m_) for m_, _ in LADDER}
    gt = pitm(A, "GARCH-t")
    if ok_all:
        last = (f"The last rung, **GJR-GARCH with skewed-t shocks**, lets bad news raise volatility more than "
                f"good news and gives the left tail more weight. "
                + ("It is the only model" if ok_all == ["GJR-skew-t"]
                   else f"The models that pass ({', '.join(ok_all)}) are the ones")
                + " whose 99% VaR passes both the Kupiec and Christoffersen tests "
                f"and whose PITs pass Berkowitz in both markets: "
                + "; ".join(f"{names.get(c, c)}: {v99(mk[c], 'GJR-skew-t')['violations']} breaches vs "
                            f"{v99(mk[c], 'GJR-skew-t')['expected']:.0f} expected" for c in codes) + ".")
    else:
        last = "No model in the ladder passes all three calibration tests in both markets."
    story = (
        f"**The chain of results.** Returns are **not Normal**: {names.get(a, a)} daily excess kurtosis is "
        f"{A['h1']['excess_kurtosis']:.1f}, with {t4['observed']} days beyond 4σ where a Normal expects "
        f"{t4['expected_normal']:.1f}. A Student-t **fixes the shape** (KS distance "
        f"{A['h2']['ks_normal']:.3f} → {A['h2']['ks_t']:.3f}), but a static t still breaches its 99% VaR on "
        f"{pct(va['Student-t']['rate'])} of days, and in bunches. The cause is **clustering**: the direction "
        f"of a day is close to a coin flip (lag-1 sign autocorrelation {A['h3']['acf_sign'][0]:+.3f}), its "
        f"size is not ({A['h3']['acf_abs'][0]:+.3f}). Clustering also **breaks Poisson**: monthly counts of "
        f"large moves have variance {A['h4']['raw'][k]['dispersion']:.1f}× their mean, and "
        f"{A['h4']['garch_filtered']['dispersion']:.2f}× once a GARCH-t filter takes the clustering out. "
        f"Adding volatility dynamics reduces the bunching (most breaches in any 10 days: "
        f"{va['Student-t']['max_cluster']} for the static t, {va['GARCH-t']['max_cluster']} for GARCH-t) but not "
        f"the bias: GARCH-t still breaches on {pct(va['GARCH-t']['rate'])} of days, and its misses are "
        f"one-sided (PIT below 1%: "
        f"{pct(gt['below_1pct'])}, above 99%: {pct(gt['above_99pct'])}). {last}"
    )
    ladder_rows = []
    for name, adds in LADDER:
        cells = []
        for c in codes:
            r = v99(mk[c], name)
            cells.append(f"{pct(r['rate'])} {'✅' if calibrated(mk[c], name) else '❌'}")
        ladder_rows.append(f"| {name} | {adds} | " + " | ".join(cells) + " |")
    ladder = "\n".join([
        "| Model | What it adds | " + " | ".join(f"{names.get(c, c)}: 99% breach rate (target 1.00%)"
                                              for c in codes) + " |",
        "|---|---|" + "---:|" * len(codes),
        *ladder_rows,
    ])
    gjr = {}
    for c in codes:
        path = ROOT / "results" / f"gjr_skewt_params_{c}.csv"
        if path.exists():
            import csv
            rows = list(csv.DictReader(path.open()))
            med = lambda key: sorted(float(r_[key]) for r_ in rows)[len(rows) // 2]
            gjr[c] = {kk: med(kk) for kk in ("alpha", "gamma", "beta", "lambda")}
    gjr_line = ""
    if gjr:
        gjr_line = ("Median GJR-skew-t parameters across monthly refits ("
                    + "; ".join(f"{names.get(c, c)}: α = {v['alpha']:.3f}, γ = {v['gamma']:.3f}, "
                                f"β = {v['beta']:.3f}, skew λ = {v['lambda']:+.3f}" for c, v in gjr.items())
                    + "). α near zero with a large γ means volatility responds mainly to *down* days, and "
                    "λ < 0 is a heavier left tail: the two asymmetries the symmetric models were missing.")
    t5 = {c: mk[c]["h2"]["tails"][2] for c in codes}
    nu_note = ("But one ν cannot fit every regime: "
               + ", ".join(f"ν = {mk[c]['h2']['nu']:.1f} for {names.get(c, c)}" for c in codes)
               + (" is" if len(codes) == 1 else " are") + " below 3, where the t has no finite fourth moment, and the fitted t over-predicts the "
               "most extreme days (beyond 5σ: "
               + "; ".join(f"{names.get(c, c)} {t5[c]['observed']} observed vs {t5[c]['expected_t']:.0f} "
                           f"predicted" for c in codes)
               + "). A single static t is averaging calm and stressed periods, which is a sign that "
               "volatility moves over time."
               if all(mk[c]["h2"]["nu"] < 3 for c in codes) else "")
    dq_path = ROOT / "results" / "data_quality.csv"
    big, bad = 0, 0
    if dq_path.exists():
        import csv
        for row_ in csv.DictReader(dq_path.open()):
            if row_["action"] == "keep":
                big += 1
                bad += "possible bad print" in row_["reason"]
    ext = "; ".join(f"{names.get(c, c)} worst {mk[c]['h1']['worst_date']} ({mk[c]['h1']['worst_simple_return'] * 100:+.1f}%), "
                    f"best {mk[c]['h1']['best_date']} ({mk[c]['h1']['best_simple_return'] * 100:+.1f}%)" for c in codes)
    extremes_line = (f"- **Extreme days are kept, not trimmed.** {ext}. `results/data_quality.csv` lists all {big} "
                     f"moves above 10%; {bad} of them reverse the next day (the signature of a bad print). "
                     "Recent extremes carry a lot of weight in tail statistics, so results can move when the "
                     "weekly refresh adds a crisis.")
    def pass95(c):
        return [x["model"] for x in mk[c]["var"] if x["alpha"] == 0.05
                and x["kupiec_p"] > 0.05 and x["christoffersen_p"] > 0.05]

    def cov95(c):
        return [x["model"] for x in mk[c]["var"] if x["alpha"] == 0.05 and x["kupiec_p"] > 0.05]

    v95_line = ("At the 95% level the picture is different, because the fat tails matter less that close to "
                "the centre. Models with the right breach rate (Kupiec p > 0.05): "
                + "; ".join(f"{names.get(c, c)}: {', '.join(cov95(c)) or 'none'}" for c in codes)
                + ". Models that also pass Christoffersen: "
                + "; ".join(f"{names.get(c, c)}: {', '.join(pass95(c)) or 'none'}" for c in codes)
                + ". GJR-skew-t at 95%: ")
    v95 = "; ".join(f"{names.get(c, c)} {next(x for x in mk[c]['var'] if x['model'] == 'GJR-skew-t' and x['alpha'] == 0.05)['violations']} vs "
                    f"{next(x for x in mk[c]['var'] if x['model'] == 'GJR-skew-t' and x['alpha'] == 0.05)['expected']:.0f}, "
                    f"Kupiec p = {p(next(x for x in mk[c]['var'] if x['model'] == 'GJR-skew-t' and x['alpha'] == 0.05)['kupiec_p'])}"
                    for c in codes)
    v95_line += v95 + "."
    es_section = ""
    if all("es" in mk[c] for c in codes):
        espct = lambda x: f"{x * 100:+.2f}%"
        def es1(m, model):
            return next(r for r in m["es"] if r["model"] == model and r["alpha"] == 0.01)
        erows = []
        for c in codes:
            for r in mk[c]["es"]:
                if r["alpha"] != 0.01:
                    continue
                flag = "\u2705" if r["z2_p"] > 0.05 else "\u274c"
                erows.append(f"| {names.get(c, c)} | {r['model']} | {espct(r['es_predicted'])} | "
                             f"{espct(r['es_realized'])} | {r['es_ratio']:.2f} | {r['z2']:+.2f} | "
                             f"{p(r['z2_p'])} {flag} |")
        models_es = [x["model"] for x in mk[codes[0]]["es"] if x["alpha"] == 0.01]
        passed = [m for m in models_es if all(es1(mk[c], m)["z2_p"] > 0.05 for c in codes)]
        def count_ok_size_bad(c):
            return [r["model"] for r in mk[c]["es"] if r["alpha"] == 0.01 and r["z2_p"] <= 0.05
                    and r["z2"] > 0 and var_pass(mk[c], r["model"])]
        gap = {c: count_ok_size_bad(c) for c in codes}
        allr = [(r["model"], r["es_ratio"]) for c in codes for r in mk[c]["es"] if r["alpha"] == 0.01]
        worst_r = max(allr, key=lambda t: abs(t[1] - 1))
        best_r = min(allr, key=lambda t: abs(t[1] - 1))
        ratios = "; ".join(
            f"{names.get(c, c)} " + ", ".join(f"{r['model']} {r['es_ratio']:.2f}" for r in mk[c]["es"]
                                              if r["alpha"] == 0.01) for c in codes)
        es_note = ("Models whose 99% ES is not rejected in either market: "
                   + (", ".join(passed) if passed else "none")
                   + ". Models that pass the 99% VaR count and independence tests but whose ES is "
                   "still rejected (realised tail deeper than forecast): "
                   + "; ".join(f"{names.get(c, c)}: {', '.join(gap[c]) or 'none'}" for c in codes)
                   + ". Realised ÷ forecast ES at 99% (1.00 = right): " + ratios + ". "
                   "With several thousand out-of-sample days the Z2 test can reject small, persistent "
                   "shortfalls, so read the ratio as the effect size: across both markets it runs from "
                   f"{worst_r[1]:.2f} ({worst_r[0]}) to {best_r[1]:.2f} ({best_r[0]}).")
        es_section = (
            "## Expected Shortfall: how deep the tail is, not just how often\n\n"
            "Passing a VaR test means the *number* of breaches is right; it says nothing about how "
            "bad they are. Expected Shortfall -- the average loss on a breach day -- is the measure "
            "Basel III / FRTB now mandates, and because it is not elicitable it needs its own "
            "backtest. Each model's ES is read off the same predictive distribution as its VaR and "
            "tested with the Acerbi-Szekely (2014) Z2 statistic (E[Z2] = 0 when the ES is right; "
            "Z2 > 0 means realised losses exceed the model's ES), with bootstrap p-values. The "
            "realised column averages the actual return on the model's own breach days.\n\n"
            "| Market | Model | Forecast ES | Realised ES | Realised / forecast | Z2 | Z2 p |\n"
            "|---|---|---:|---:|---:|---:|---:|\n"
            + "\n".join(erows) + "\n\n" + es_note + "\n")

    fz_section = ""
    if all("fz" in mk[c] for c in codes):
        frows = []
        for c in codes:
            for r in mk[c]["fz"]:
                if r["alpha"] != 0.01:
                    continue
                mark = "\u2705" if r["in_mcs"] else "\u274c"
                dm = "best" if r["model"] == r["best_model"] else f"{r['dm_vs_best']:+.2f} ({peq(r['dm_p'])})"
                frows.append(f"| {names.get(c, c)} | {r['model']} | {r['fz_loss']:.4f} | {dm} | "
                             f"{p(r['mcs_p'])} {mark} |")
        best_by = {c: next(r["best_model"] for r in mk[c]["fz"] if r["alpha"] == 0.01) for c in codes}
        def mcs_set(c, a):
            return [r["model"] for r in mk[c]["fz"] if r["alpha"] == a and r["in_mcs"]]
        fz_note = (
            "Lowest average loss (the sharpest joint VaR/ES forecast) at 99%: "
            + "; ".join(f"{names.get(c, c)} **{best_by[c]}**" for c in codes)
            + ". The 90% Model Confidence Set -- the models that cannot be told apart from the best -- is "
            + "; ".join(f"{names.get(c, c)}: {{{', '.join(mcs_set(c, 0.01)) or 'none'}}} at 99%, "
                        f"{{{', '.join(mcs_set(c, 0.05)) or 'none'}}} at 95%" for c in codes)
            + ".")
        if all("fz_by_year" in mk[c] for c in codes):
            stab = []
            sps = []
            for c in codes:
                yrs = mk[c]["fz_by_year"]
                b = best_by[c]
                order = sorted({r["model"]: r["fz_loss"] for r in mk[c]["fz"] if r["alpha"] == 0.01}.items(),
                               key=lambda t: t[1])
                ru = order[1][0]
                by_y = {}
                for r in yrs:
                    by_y.setdefault(r["year"], {})[r["model"]] = r["fz_loss"]
                ny = len(by_y)
                top = sum(1 for v in by_y.values() if min(v, key=v.get) == b)
                beat = sum(1 for v in by_y.values() if v[b] < v[ru])
                from scipy.stats import binomtest
                sp = binomtest(beat, ny, 0.5).pvalue
                sps.append(sp)
                stab.append(f"{names.get(c, c)}: {b} is the best model in {top} of {ny} calendar years "
                            f"and beats the runner-up ({ru}) in {beat} of {ny} (sign test {peq(sp)})")
            fz_note += (" **Is it stable, or carried by a few crises?** Scoring each calendar year "
                        "separately: " + "; ".join(stab) + " (`results/fz_by_year.csv`)."
                        + (" Year by year the best model and the runner-up trade places often enough "
                           "that a single year of data would not separate them; the full-sample gap is "
                           "a modest edge that only becomes significant over decades."
                           if all(v > 0.05 for v in sps) else
                           " The best model also wins a significant majority of individual years."))
        fz_section = (
            "## Which forecast is sharpest: a graded ranking, not pass/fail\n\n"
            "A VaR test and an ES test each give a verdict per model; neither says which calibrated model "
            "is *better*, nor whether a gap between two models is real or noise. The 2016 result that "
            "resolves ES's non-elicitability is that the pair (VaR, ES) is **jointly** elicitable: there is "
            "a strictly consistent scoring function for the two together even though ES has none alone. "
            "Scoring every model each day with the Fissler-Ziegel 0-homogeneous loss (lower = sharper), "
            "comparing each with the best by a Diebold-Mariano test, and running Hansen-Lunde-Nason's "
            "Model Confidence Set turns the ladder into an ordering with error control. The loss is "
            "scale-invariant, so days of calm and crisis contribute on the same footing.\n\n"
            "| Market | Model | FZ loss (99%) | DM vs best | MCS p-value |\n"
            "|---|---|---:|---:|---:|\n"
            + "\n".join(frows) + "\n\n" + fz_note + "\n")

    murphy_section = ""
    if all("murphy" in mk[c] for c in codes):
        def mu99(m, model):
            return next(r for r in m["murphy"] if r["model"] == model and r["alpha"] == 0.01)
        best_by = {c: next(r["best_model"] for r in mk[c]["murphy"] if r["alpha"] == 0.01)
                   for c in codes}
        lines = []
        share_min = {}
        for c in codes:
            best = best_by[c]
            rows = [r for r in mk[c]["murphy"] if r["alpha"] == 0.01 and r["model"] != best]
            fr = [r["frac_theta_best_better"] for r in rows]
            gs = [r["gap_share_best"] for r in rows]
            dominated = [r["model"] for r in rows if r["dominated_by_best"]]
            share_min[c] = min(gs)
            lines.append(
                f"- **{names.get(c, c)}**: lowest pinball loss is **{best}**. Against each rival it has the "
                f"lower elementary score at {min(fr) * 100:.0f}–{max(fr) * 100:.0f}% of the thresholds where "
                f"the two differ, and {min(gs) * 100:.0f}–{max(gs) * 100:.0f}% of the total score gap is in "
                f"its favour"
                + (f"; it dominates {', '.join(dominated)} outright." if dominated else "."))
        if all(v >= 0.8 for v in share_min.values()):
            murphy_note = ("Strict dominance at every threshold does not hold, so a loss that weighted only "
                           "the few thresholds where a rival wins could prefer it. But at least four-fifths "
                           "of every score gap favours the winner, so the ranking is not an artefact of "
                           "choosing one scoring function.")
        else:
            murphy_note = ("For at least one rival a large share of the score gap lies on the other side, so "
                           "which model is 'best' depends on which part of the tail a loss emphasises. The "
                           "average ranking above should be read with that caveat.")
        murphy_section = (
            "### Robust or just lucky? Murphy diagrams\n\n"
            "A ranking by one loss (above) can flip under another. Ehm, Gneiting, Jordan & Kruger "
            "(2016) show every consistent scoring function for a quantile is a mixture of **elementary "
            "scores**, one per threshold. Plotting the mean elementary score against the threshold (the "
            "Murphy diagram) settles it: if one forecast's curve lies below another's *everywhere*, it "
            "wins under every reasonable loss, not just the one chosen. The chart shows each model's "
            "score minus the best model's.\n\n"
            + fig("murphy", "Murphy diagram of the 99% VaR forecasts") + "\n\n"
            + "\n".join(lines) + "\n\n" + murphy_note + "\n")

    timing_section = ""
    if all(mk[c].get("timing") for c in codes):
        trows, tlines = [], []
        for c in codes:
            bh = next(x for x in mk[c]["timing"] if x["model"] == "Buy and hold")
            trows.append(f"| {names.get(c, c)} | Buy and hold | 1.00 | {pct(bh['ann_return'], 1)} | "
                         f"{pct(bh['ann_vol'], 1)} | {bh['sharpe']:.2f} | | | "
                         f"{pct(bh['max_drawdown'], 0)} | {pct(bh['worst_day'], 1)} |")
            for x in mk[c]["timing"]:
                if x["model"] == "Buy and hold":
                    continue
                name = f"**{x['model']}**" if x["primary"] else x["model"]
                trows.append(
                    f"| {names.get(c, c)} | {name} | {x['avg_exposure']:.2f} | {pct(x['ann_return'], 1)} | "
                    f"{pct(x['ann_vol'], 1)} | {x['sharpe']:.2f} | {x['alpha_ann'] * 100:+.1f}% "
                    f"({x['alpha_t']:+.2f}) | {x['sharpe_diff']:+.2f} [{x['sharpe_diff_lo']:+.2f}, "
                    f"{x['sharpe_diff_hi']:+.2f}] | {pct(x['max_drawdown'], 0)} | {pct(x['worst_day'], 1)} |")
            t = next(x for x in mk[c]["timing"] if x["primary"])
            n_sig = sum(1 for x in mk[c]["timing"] if x["model"] != "Buy and hold" and x["alpha_p"] < 0.05)
            n_mod = sum(1 for x in mk[c]["timing"] if x["model"] != "Buy and hold")
            tlines.append(
                f"- **{names.get(c, c)}** ({t['start'][:4]}–{t['end'][:4]}, {t['days']:,} days): the "
                f"{t['model']} rule has alpha {t['alpha_ann'] * 100:+.1f}% a year "
                f"({peq(t['alpha_p'])}) and a Sharpe ratio {t['sharpe_diff']:+.2f} away from buy and hold "
                f"(bootstrap {peq(t['sharpe_diff_p'])}; first half {t['sharpe_diff_first_half']:+.2f}, "
                f"second half {t['sharpe_diff_second_half']:+.2f}). Volatility is {pct(t['ann_vol'], 1)} "
                f"against {pct(bh['ann_vol'], 1)}, the worst day {pct(t['worst_day'], 1)} against "
                f"{pct(bh['worst_day'], 1)}, and the 1%-worst day {pct(t['q01_day'], 1)} against "
                f"{pct(bh['q01_day'], 1)}, at an average exposure of {t['avg_exposure']:.2f}. "
                f"{n_sig} of the {n_mod} models {'has' if n_sig == 1 else 'have'} a significant alpha at 5%.")
        prim = [next(x for x in mk[c]["timing"] if x["primary"]) for c in codes]
        if all(x["alpha_p"] < 0.05 and x["alpha_ann"] > 0 for x in prim):
            n_pairs = sum(1 for c in codes for x in mk[c]["timing"] if x["model"] != "Buy and hold")
            tnote = ("The forecast earns a significant alpha in both markets after costs. "
                     f"{n_pairs} model-market pairs were examined, so read it with that multiplicity in mind.")
        elif any(x["alpha_p"] < 0.05 and x["alpha_ann"] > 0 for x in prim):
            tnote = ("The alpha is significant in one market only, so it is not a robust result. What is "
                     "common to both markets is the change in risk, not in return.")
        else:
            tnote = ("**No alpha.** A forecast that is well calibrated for risk does not, by this rule, "
                     "produce a better risk-adjusted return: the Sharpe difference is inside its bootstrap "
                     "interval in both markets, in line with the out-of-sample critique of volatility-managed "
                     "portfolios (Cederburg et al., 2020). What the forecast does deliver is risk control: "
                     "smaller extreme days at a similar Sharpe ratio, which is what a risk model is for.")
        timing_section = (
            "## H6 Economic value: does acting on the forecast pay?\n\n"
            "Calibration says a forecast is statistically right. It does not say the forecast is worth "
            "acting on. The simplest action is risk targeting: hold less of the index when the model's 95% "
            "expected shortfall for tomorrow is high and more when it is low (Moreira and Muir, 2017). "
            f"Exposure is the median of the model's own past ES forecasts divided by today's, capped at "
            f"{st['timing_cap']:.0f}×, starting after {st['timing_warmup']} forecast days, with "
            f"{st['timing_cost_bp']:.0f} bp charged per unit of exposure traded. The rule, the cap, the cost "
            f"and the primary model ({st['timing_primary']}) were fixed before the rule was run on real "
            "data (`mdt/timing.py`); the other models are shown as a specification check, not as extra "
            "chances to find a result.\n\n"
            "| Market | Exposure driven by | Avg exposure | Return | Volatility | Sharpe | Alpha/yr (t) | "
            "Sharpe − buy&hold [95%] | Max drawdown | Worst day |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            + "\n".join(trows) + "\n\n" + "\n".join(tlines) + "\n\n" + tnote + "\n\n"
            "Returns are index price returns: no dividends, and no interest on the cash held (or paid) when "
            "exposure differs from one, so these are not excess-return Sharpe ratios.\n")

    return f"""# market-distribution-tests

**Five textbook distributions, each turned into a claim about markets and tested out-of-sample on
S&P 500 and KOSPI daily returns.**

Normal, Student-t, Bernoulli, Poisson and Uniform are usually taught as shapes to draw. Here each one
becomes a falsifiable hypothesis with a proper test, and the results are tied together by one
mechanism: volatility clustering. Forecasts for day *t* use only data up to *t*−1, and a unit test
enforces it.

**Interactive version: [{PAGES.replace('https://', '')}]({PAGES})**

{fig("hero", "Log-density of standardised daily returns with Normal and Student-t fits")}

## Research at a glance

{glance}

{story}

## H1 Normal and H2 Student-t: the tails

{h1_line(codes[0])}
{h1_line(codes[1]) if len(codes) > 1 else ''}

Fat tails shrink as returns are aggregated, but a Student-t with ν around
{', '.join(f"{mk[c]['h2']['nu']:.1f} ({names.get(c, c)})" for c in codes)} describes the daily shape far
better than the Normal. {nu_note} The real test is a forecast. Six models, each adding one ingredient, plus one challenger, produce a
one-day 99% VaR every day, out-of-sample. ✅ means the model passes Kupiec, Christoffersen and Berkowitz
(all p > 0.05).

{ladder}

{gjr_line}

{fig("var_breaches", "99% VaR breaches divided by expected, per model")}

| Market | Model | Breaches | Expected | Rate | Kupiec p (right rate) | Christoffersen p (no clustering) |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(var_rows)}

{v95_line}

Where the breaches land in time shows why the unconditional models fail: they arrive in bursts
during stress periods.

{fig("breach_timeline", "Timeline of VaR breaches per model")}

{es_section}
{fz_section}
{murphy_section}
## H3 Bernoulli: is each day a coin flip?

{h3_line(codes[0])}
{h3_line(codes[1]) if len(codes) > 1 else ''}

{fig("bernoulli", "Autocorrelation of return sign vs absolute return")}

## H4 Poisson: do big moves arrive independently?

Threshold fixed in advance at {k}σ (full-sample σ). Counts are per calendar month.

{h4_line(codes[0])}
{h4_line(codes[1]) if len(codes) > 1 else ''}

Sensitivity of the dispersion ratio to the threshold: {'; '.join(sens)}.

{fig("poisson", "Monthly counts of large moves vs Poisson")}

## H5 Uniform: are the forecasts calibrated?

The probability integral transform F<sub>t|t−1</sub>(r<sub>t</sub>) of a correct forecast is
Uniform(0,1) and independent over time (Diebold, Gunther and Tay, 1998). The Berkowitz (2001)
test checks mean, variance and autocorrelation of Φ<sup>−1</sup>(PIT) jointly.

{fig("pit", "PIT histograms per model")}

| Market | Model | KS distance | Berkowitz p | PIT < 1% | PIT > 99% |
|---|---|---:|---:|---:|---:|
{chr(10).join(pit_rows)}

With several thousand out-of-sample days these tests have a lot of power, so even a good model can be
rejected for small deviations. Read the KS distance and the tail frequencies as effect sizes.
Historical simulation has the smallest KS distance but still fails in the tails, which is why the
calibration verdict also requires the 99% VaR tests. (Its PIT is a mid-rank among 250 past returns while
its VaR is an interpolated quantile, so its two 1% rates differ slightly.)

{timing_section}
## Method

| | |
|---|---|
| Data | Yahoo Finance index closes (`^GSPC`, `^KS11`), daily log returns. Index levels, not total return. |
| Cleaning | Weekend rows and unchanged-close zero-volume rows (stale holiday prints) dropped. Moves above 10% are kept and listed in `results/data_quality.csv` for review. |
| Static models | Normal and Student-t (MLE) on the trailing {st['window']} days; historical simulation on the trailing {st['hs_window']} days. |
| GARCH | GARCH(1,1) with Normal or standardised-t shocks, and GJR-GARCH(1,1) with Hansen skewed-t shocks; constant mean (`arch`). GJR-FHS keeps the GJR fit but takes the shock quantiles and ES from the window's own standardised residuals (filtered historical simulation). Re-estimated every {st['refit']} days on the trailing {st['window']} days; variance filtered forward daily with fixed parameters. |
| Point-in-time | Every forecast for day *t* uses returns dated *t*−1 or earlier. `tests/test_forecast.py` multiplies all returns after a cut-off by 5 and checks that earlier forecasts do not move. |
| VaR tests | Kupiec (1995) unconditional coverage, Christoffersen (1998) independence. |
| ES backtest | Acerbi-Szekely (2014) Z2 statistic with bootstrap p-values; ES read off the same predictive law as the VaR. |
| Model ranking | Fissler-Ziegel 0-homogeneous joint (VaR, ES) loss, Diebold-Mariano (1995) tests, and the Hansen-Lunde-Nason (2011) Model Confidence Set (moving-block bootstrap); Murphy diagrams (Ehm et al. 2016) for threshold-wise dominance. |
| Economic value | Risk-targeted exposure from each model's ES forecast against buy and hold: alpha with Newey-West errors, Sharpe difference with a paired moving-block bootstrap (63-day blocks), net of costs. |
| Refresh | GitHub Actions re-downloads prices, reruns the tests, and regenerates this README, the figures and the site every week. |

Last run: {s['generated_utc']}. All numbers above are read from [`results/summary.json`](results/summary.json).

## Limitations

- **Index levels without dividends.** This understates the mean by roughly the dividend yield, which
  barely matters for one-day tails but does shift the share of up days slightly.
- **Single-name price limits.** Korean stocks had a ±15% daily limit until June 2015 (±30% since),
  which can truncate KOSPI index tails in the earlier years.
- **Many tests, large samples.** Some p-values will be small by chance or for economically trivial
  deviations. The figures and effect sizes matter more than any single p-value.
- **One passing model is not a proven model.** GJR-skew-t passing at 99% is one level, two markets,
  and a handful of tests; it was added after the symmetric models failed, so treat it as the next
  hypothesis, not a final answer. No realised-volatility inputs or regime switching are tried.
{extremes_line}

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_all.py --refresh   # download prices, run every test (about 3 minutes)
python scripts/make_figures.py
python scripts/build_readme.py
pytest -q                             # simulation-based tests, including the no-lookahead check
```

```
mdt/forecast.py      rolling out-of-sample predictive distributions (7 models)
mdt/hypotheses.py    H1 to H5 tests, Kupiec, Christoffersen, Berkowitz
mdt/timing.py        H6: risk-targeted exposure, alpha and Sharpe-difference tests
mdt/data.py          download, cleaning audit, log returns
scripts/             run_all, make_figures, build_readme
docs/                GitHub Pages site (index.html + data.json)
results/             summary.json, CSV outputs, GJR-skew-t parameter paths, run_log.csv
tests/               known-distribution simulations and the lookahead test
```

## References

- Acerbi, C., Szekely, B. (2014). Backtesting expected shortfall. *Risk*.
- Barone-Adesi, G., Giannopoulos, K., Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*.
- Berkowitz, J. (2001). Testing density forecasts, with applications to risk management. *JBES*.
- Cederburg, S., O'Doherty, M., Wang, F., Yan, X. (2020). On the performance of volatility-managed portfolios. *Journal of Financial Economics*.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*.
- Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. *Quantitative Finance*.
- Diebold, F., Gunther, T., Tay, A. (1998). Evaluating density forecasts. *International Economic Review*.
- Diebold, F., Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*.
- Ehm, W., Gneiting, T., Jordan, A., Kruger, F. (2016). Of quantiles and expectiles: consistent scoring functions, Choquet representations and forecast rankings. *JRSS-B*.
- Fissler, T., Ziegel, J. (2016). Higher order elicitability and Osband's principle. *Annals of Statistics*.
- Hansen, P., Lunde, A., Nason, J. (2011). The model confidence set. *Econometrica*.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
- Moreira, A., Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*.
- Nolde, N., Ziegel, J. (2017). Elicitability and backtesting: perspectives for banking regulation. *Annals of Applied Statistics*.
- Patton, A., Ziegel, J., Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and value-at-risk). *Journal of Econometrics*.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "results" / "summary.json"))
    ap.add_argument("--out", default=str(ROOT / "README.md"))
    a = ap.parse_args()
    s = json.loads(Path(a.summary).read_text())
    if s.get("synthetic") and Path(a.out).resolve() == (ROOT / "README.md").resolve():
        raise SystemExit("refusing to write README.md from synthetic results")
    Path(a.out).write_text(build(s))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
