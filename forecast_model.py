"""
CLIMA-Sentinel Osun - forecast engine v0.1 (one end-to-end reproducible script)
PRACTICE DATA ONLY - NOT REAL OSUN DHIS2 OR NiMet DATA.

Input  (same folder): dhis2_practice_export.csv, reporting_rates_practice.csv,
                      climate_practice.csv, truth_practice.csv (optional)
Output (same folder): forecasts_live.csv      - 1-3 month forecasts for every LGA
                      validation_summary.csv  - out-of-sample accuracy, raw vs
                                                data-quality-adjusted, by trust band

Method
  * Trust score per LGA-month-disease, same rules as the web page
    (50 x completeness + 20 x timeliness + 20 not outlier + 10 not repeat);
    outlier = more than 3x above or below the LGA's median for the same
    calendar month in the other years.
  * Two versions of the case series:
      RAW      = value as reported in DHIS2
      ADJUSTED = reported / completeness; flagged outliers and repeats set to
                 missing (cholera spikes are kept: they may be real outbreaks);
                 model weighted by trust score
  * Direct multi-horizon negative binomial models (h = 1, 2, 3 months ahead).
    For target month t, predictors are only what is known at month t-h:
      log(cases[t-h] + 1), rainfall[t-h], rainfall[t-h-1], max temp[t-h]
      (+ squared), flood[t-h], calendar month of t, LGA, linear trend.
  * Rolling-origin validation by year: train on all data before year Y,
    forecast every month of Y, for Y = 2022, 2023, 2024, 2025.
    Accuracy is judged against the TRUE counts (possible only with practice data).
  * 80% forecast ranges come from the validation errors in the same trust band
    (low-trust LGAs therefore get wider ranges).
  * Cholera/AWD is rare and bursty, so it is NOT forecast as a count. Instead a
    logistic model gives the risk (%) of an outbreak month (>= 5 suspected cases)
    h months ahead, from rainfall, flooding, recent cases and the LGA's flood
    history. Validated with the Brier score and AUC against the true counts.
  * Alert levels compare the forecast with the LGA's usual level for that
    calendar month (median of adjusted values in the last 3 years):
    Alert = 1.5x usual or more, Watch = 1.2x to 1.5x.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

D = ""  # files in the same folder as this script
CHOLERA = "Cholera/AWD suspected cases"
HORIZONS = [1, 2, 3]
VAL_YEARS = [2022, 2023, 2024, 2025]

exp = pd.read_csv(D + "dhis2_practice_export.csv", dtype={"period": str})
rates = pd.read_csv(D + "reporting_rates_practice.csv", dtype={"period": str})
clim = pd.read_csv(D + "climate_practice.csv", dtype={"period": str})
try:
    truth = pd.read_csv(D + "truth_practice.csv", dtype={"period": str})
except FileNotFoundError:
    truth = None

lgas = sorted(rates.orgunit.unique())
periods = sorted(rates.period.unique())
diseases = list(exp.dataelement.unique())

# full grid LGA x period x disease
grid = pd.MultiIndex.from_product([diseases, lgas, periods],
                                  names=["dataelement", "orgunit", "period"]).to_frame(index=False)
df = grid.merge(exp, how="left").merge(rates, how="left").merge(clim, how="left")
if truth is not None:
    df = df.merge(truth.rename(columns={"value": "truth"}), how="left")
df = df.sort_values(["dataelement", "orgunit", "period"]).reset_index(drop=True)
df["compl"] = df.actual_reports / df.expected_reports
df["timely"] = np.where(df.actual_reports > 0, df.reports_on_time / df.actual_reports, 0)
df["date"] = pd.PeriodIndex(df.period, freq="M")
df["year"] = df.date.dt.year
df["month"] = df.date.dt.month
df["t"] = (df.year - 2018) * 12 + df.month - 1

# ---- trust score (mirrors index.html) --------------------------------------
def flags(g):
    v = g.value.to_numpy()
    n = len(v); out = np.zeros(n, bool); rep = np.zeros(n, bool)
    for i in range(n):
        if np.isnan(v[i]):
            continue
        # same calendar month in the other years (handles the strong seasonality)
        nb = [v[j] for j in range(i % 12, n, 12) if j != i and not np.isnan(v[j])]
        if nb:
            med = np.median(nb)
            if med >= 10 and (v[i] > 3 * med or v[i] < med / 3):
                out[i] = True
        if i > 0 and not np.isnan(v[i - 1]) and v[i] == v[i - 1] and v[i] > 0:
            rep[i] = True
    return pd.DataFrame({"outlier": out, "repeat": rep}, index=g.index)

df[["outlier", "repeat"]] = df.groupby(["dataelement", "orgunit"], group_keys=False).apply(flags)
pen = df.dataelement != CHOLERA
df["trust"] = np.where(df.value.isna(), 0,
    np.round(50 * df.compl + 20 * df.timely
             + np.where(df.outlier & pen, 0, 20) + np.where(df.repeat, 0, 10)))
df["band"] = pd.cut(df.trust, [-1, 59.5, 79.5, 101], labels=["Low", "Moderate", "High"])

# ---- adjusted series -------------------------------------------------------
df["raw"] = df.value
adj = df.value / df.compl.where(df.compl > 0)
drop = (df.outlier & pen) | df.repeat
df["adjusted"] = adj.mask(drop)

# ---- design matrix for direct h-step models --------------------------------
def design(sub, series, h):
    """sub: one disease, all LGAs. Returns X, y, weights, meta."""
    rows = []
    for lga, g in sub.groupby("orgunit"):
        g = g.sort_values("t").reset_index(drop=True)
        s = g[series]
        lag = s.shift(h)
        # if the lagged value is missing, carry forward the last known value
        lag = lag.fillna(s.ffill().shift(h))
        r = pd.DataFrame({
            "orgunit": lga, "period": g.period, "year": g.year, "month": g.month, "t": g.t,
            "y": s, "truth": g.get("truth"), "trust_origin": g.trust.shift(h),
            "band_origin": g.band.shift(h),
            "log_lag": np.log1p(lag),
            "rain_h": g.rainfall_mm.shift(h) / 100, "rain_h1": g.rainfall_mm.shift(h + 1) / 100,
            "tmax_h": g.tmax_c.shift(h) - 31, "flood_h": g.flood_event.shift(h),
            "w": (g.trust.shift(0) / 100).clip(lower=0.2) if series == "adjusted" else 1.0,
        })
        r["tmax_h2"] = r.tmax_h ** 2
        rows.append(r)
    return pd.concat(rows, ignore_index=True)

XCOLS = ["log_lag", "rain_h", "rain_h1", "tmax_h", "tmax_h2", "flood_h", "t"]

def make_X(d, lga_levels):
    X = d[XCOLS].astype(float).copy()
    for m in range(2, 13):
        X[f"m{m}"] = (d.month == m).astype(float)
    for l in lga_levels[1:]:
        X[f"lga_{l}"] = (d.orgunit == l).astype(float)
    return sm.add_constant(X, has_constant="add")

def fit_predict(train, test, lga_levels, weighted):
    tr = train.dropna(subset=["y"] + XCOLS)
    Xtr = make_X(tr, lga_levels)
    # estimate NB dispersion from a Poisson fit, then fit NB GLM
    w = tr.w.to_numpy() if weighted else None
    pois = sm.GLM(tr.y, Xtr, family=sm.families.Poisson(), var_weights=w).fit()
    mu = pois.mu
    alpha = max(1e-3, np.mean(((tr.y - mu) ** 2 - mu) / mu ** 2))
    nb = sm.GLM(tr.y, Xtr, family=sm.families.NegativeBinomial(alpha=alpha),
                var_weights=w).fit()
    te = test.dropna(subset=XCOLS).copy()
    te["pred"] = nb.predict(make_X(te, lga_levels))
    return te, nb, alpha

# ---- rolling-origin validation ---------------------------------------------
val_rows, err_rows = [], []
COUNT_DISEASES = [d for d in diseases if d != CHOLERA]
for dis in COUNT_DISEASES:
    sub = df[df.dataelement == dis]
    for h in HORIZONS:
        for series in ["raw", "adjusted"]:
            dd = design(sub, series, h)
            for Y in VAL_YEARS:
                tr = dd[dd.year < Y]; te = dd[dd.year == Y]
                te, _, _ = fit_predict(tr, te, lgas, weighted=(series == "adjusted"))
                te = te.dropna(subset=["truth"])
                te["abs_err"] = (te.pred - te.truth).abs()
                te["log_ratio"] = np.log1p(te.truth) - np.log1p(te.pred)
                te["disease"] = dis; te["h"] = h; te["series"] = series
                err_rows.append(te[["disease", "h", "series", "orgunit", "period",
                                    "band_origin", "trust_origin", "pred", "truth",
                                    "abs_err", "log_ratio"]])
        # seasonal naive baseline: same month last year, as reported
        g = sub.sort_values(["orgunit", "t"]).copy()
        g["pred"] = g.groupby("orgunit").raw.shift(12)
        g = g[g.year.isin(VAL_YEARS)].dropna(subset=["pred", "truth"])
        g["abs_err"] = (g.pred - g.truth).abs()
        g["log_ratio"] = np.log1p(g.truth) - np.log1p(g.pred)
        g["disease"] = dis; g["h"] = h; g["series"] = "seasonal_naive"
        g["band_origin"] = g.band; g["trust_origin"] = g.trust
        err_rows.append(g[["disease", "h", "series", "orgunit", "period", "band_origin",
                           "trust_origin", "pred", "truth", "abs_err", "log_ratio"]])

errs = pd.concat(err_rows, ignore_index=True)
errs["mape_like"] = errs.abs_err / errs.truth.clip(lower=1) * 100

summ = (errs.groupby(["disease", "h", "series", "band_origin"], observed=True)
            .agg(n=("abs_err", "size"), mae=("abs_err", "mean"),
                 median_pct_error=("mape_like", "median")).reset_index())
overall = (errs.groupby(["disease", "h", "series"])
               .agg(n=("abs_err", "size"), mae=("abs_err", "mean"),
                    median_pct_error=("mape_like", "median")).reset_index())
overall["band_origin"] = "All"
summary = pd.concat([overall, summ], ignore_index=True)
summary["mae"] = summary.mae.round(1); summary["median_pct_error"] = summary.median_pct_error.round(1)
summary.to_csv(D + "validation_summary.csv", index=False)

# empirical 80% range multipliers from adjusted-model validation, by disease/h/band
q = (errs[errs.series == "adjusted"]
     .groupby(["disease", "h", "band_origin"], observed=True).log_ratio
     .quantile([0.1, 0.9]).unstack().rename(columns={0.1: "q10", 0.9: "q90"}).reset_index())
q_all = (errs[errs.series == "adjusted"].groupby(["disease", "h"]).log_ratio
         .quantile([0.1, 0.9]).unstack().rename(columns={0.1: "q10", 0.9: "q90"}).reset_index())


# ---- cholera/AWD outbreak-risk model (logistic) ----------------------------
OUTBREAK = 5
def chol_design(h):
    sub = df[df.dataelement == CHOLERA]
    rows = []
    for lga, g in sub.groupby("orgunit"):
        g = g.sort_values("t").reset_index(drop=True)
        s = g.adjusted.ffill()
        recent = s.shift(h).rolling(3, min_periods=1).max()
        r = pd.DataFrame({"orgunit": lga, "period": g.period, "year": g.year,
            "month": g.month, "t": g.t,
            "y": (g.adjusted >= OUTBREAK).astype(float).where(g.adjusted.notna()),
            "y_true": (g.truth >= OUTBREAK).astype(float) if "truth" in g else np.nan,
            "trust_origin": g.trust.shift(h),
            "recent_cases": np.log1p(recent),
            "rain_h": g.rainfall_mm.shift(h) / 100,
            "flood_h": g.flood_event.shift(h),
            "flood_hist": g.flood_event.shift(h).expanding().mean(),
            "rain_season": g.month.between(4, 10).astype(float)})
        rows.append(r)
    return pd.concat(rows, ignore_index=True)

RCOLS = ["recent_cases", "rain_h", "flood_h", "flood_hist", "rain_season"]
def risk_fit(tr):
    tr = tr.dropna(subset=["y"] + RCOLS)
    m = sm.GLM(tr.y, sm.add_constant(tr[RCOLS]), family=sm.families.Binomial()).fit()
    return m
def risk_pred(m, te):
    return m.predict(sm.add_constant(te[RCOLS], has_constant="add"))

def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return (np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))

chol_val = []
for h in HORIZONS:
    dd = chol_design(h)
    for Y in VAL_YEARS:
        tr = dd[dd.year < Y]; te = dd[dd.year == Y].dropna(subset=RCOLS + ["y_true"]).copy()
        te["p"] = risk_pred(risk_fit(tr), te)
        # baseline: share of earlier years with an outbreak in that LGA-month
        base = tr.groupby(["orgunit", "month"]).y.mean().rename("p_base")
        te = te.join(base, on=["orgunit", "month"])
        te["p_base"] = te.p_base.fillna(tr.y.mean())
        te["h"] = h
        chol_val.append(te)
cv = pd.concat(chol_val, ignore_index=True)
crows = []
for h, g in cv.groupby("h"):
    for name, col in [("risk_model", "p"), ("seasonal_history", "p_base")]:
        crows.append({"disease": CHOLERA, "h": h, "series": name, "band_origin": "All",
                      "n": len(g), "outbreak_months": int(g.y_true.sum()),
                      "brier": round(float(np.mean((g[col] - g.y_true) ** 2)), 4),
                      "auc": round(float(auc(g.y_true, g[col])), 3)})
chol_summary = pd.DataFrame(crows)
summary = pd.concat([summary, chol_summary], ignore_index=True)
summary.to_csv(D + "validation_summary.csv", index=False)

# ---- live forecasts: Jan-Mar 2026 from origin Dec 2025 ---------------------
last_t = df.t.max()
live = []
for dis in COUNT_DISEASES:
    sub = df[df.dataelement == dis]
    # usual level for each calendar month: median adjusted value in the last 3 years
    usual = sub[sub.year >= sub.year.max() - 2].groupby(["orgunit", "month"]).adjusted.median()
    for h in HORIZONS:
        dd = design(sub, "adjusted", h)
        # build rows for target months t = last_t + h using data at last_t
        target_rows = []
        for lga, g in sub.groupby("orgunit"):
            g = g.sort_values("t").reset_index(drop=True)
            o = g.iloc[-1]; o1 = g.iloc[-2]
            s_last = g.adjusted.ffill().iloc[-1]
            tgt = pd.Period(o.period, "M") + h
            target_rows.append({"orgunit": lga, "period": tgt.strftime("%Y%m"),
                "year": tgt.year, "month": tgt.month, "t": last_t + h,
                "log_lag": np.log1p(s_last), "rain_h": o.rainfall_mm / 100,
                "rain_h1": o1.rainfall_mm / 100, "tmax_h": o.tmax_c - 31,
                "tmax_h2": (o.tmax_c - 31) ** 2, "flood_h": o.flood_event,
                "trust_origin": g.trust.iloc[-3:].mean(),  # last 3 months
                "origin": o.period})
        tgt = pd.DataFrame(target_rows)
        tgt["band_origin"] = pd.cut(tgt.trust_origin, [-1, 59.5, 79.5, 101],
                                    labels=["Low", "Moderate", "High"]).astype(str)
        res, _, _ = fit_predict(dd, tgt, lgas, weighted=True)
        for _, r in res.iterrows():
            qq = q[(q.disease == dis) & (q.h == h) & (q.band_origin == r.band_origin)]
            if qq.empty or len(errs[(errs.series == "adjusted") & (errs.disease == dis) &
                                    (errs.h == h) & (errs.band_origin == r.band_origin)]) < 30:
                qq = q_all[(q_all.disease == dis) & (q_all.h == h)]
            lo = max(0, np.expm1(np.log1p(r.pred) + qq.q10.iat[0]))
            hi = np.expm1(np.log1p(r.pred) + qq.q90.iat[0])
            u = usual.get((r.orgunit, r.month), np.nan)
            ratio = r.pred / u if u and u > 0 else np.nan
            alert = "Alert" if ratio >= 1.5 else "Watch" if ratio >= 1.2 else "Normal"
            live.append({"disease": dis, "orgunit": r.orgunit, "origin": r.origin,
                         "target_period": r.period, "horizon_months": h,
                         "forecast": round(r.pred), "low80": round(lo), "high80": round(hi),
                         "usual_for_month": None if np.isnan(u) else round(u),
                         "ratio_to_usual": None if np.isnan(ratio) else round(ratio, 2),
                         "alert": alert, "trust_last3m": round(r.trust_origin),
                         "trust_band": r.band_origin,
                         "rain_last_month_mm": round(r.rain_h * 100, 1),
                         "flood_last_month": int(r.flood_h), "outbreak_risk_pct": None})

for h in HORIZONS:
    dd = chol_design(h)
    m = risk_fit(dd)
    sub = df[df.dataelement == CHOLERA]
    for lga, g in sub.groupby("orgunit"):
        g = g.sort_values("t").reset_index(drop=True)
        o = g.iloc[-1]
        tgt = pd.Period(o.period, "M") + h
        row = pd.DataFrame([{
            "recent_cases": np.log1p(g.adjusted.ffill().iloc[-3:].max()),
            "rain_h": o.rainfall_mm / 100, "flood_h": o.flood_event,
            "flood_hist": g.flood_event.mean(),
            "rain_season": float(4 <= tgt.month <= 10)}])
        p = float(risk_pred(m, row).iloc[0])
        tr3 = g.trust.iloc[-3:].mean()
        live.append({"disease": CHOLERA, "orgunit": lga, "origin": o.period,
            "target_period": tgt.strftime("%Y%m"), "horizon_months": h,
            "forecast": None, "low80": None, "high80": None,
            "usual_for_month": None, "ratio_to_usual": None,
            "alert": "Alert" if p >= 0.30 else "Watch" if p >= 0.15 else "Normal",
            "trust_last3m": round(tr3),
            "trust_band": "Low" if tr3 < 59.5 else "Moderate" if tr3 < 79.5 else "High",
            "rain_last_month_mm": round(o.rainfall_mm, 1),
            "flood_last_month": int(o.flood_event),
            "outbreak_risk_pct": round(p * 100, 1)})

pd.DataFrame(live).to_csv(D + "forecasts_live.csv", index=False)

# ---- console report -----------------------------------------------------------
pd.set_option("display.width", 160)
print("OVERALL out-of-sample accuracy vs TRUE counts, 2022-2025 (MAE = mean absolute error, cases)")
print(overall.pivot_table(index=["disease", "h"], columns="series", values="mae").round(1))
print("\nAdjusted vs raw model, MAE by trust band (h=1):")
print(summ[summ.h == 1].pivot_table(index=["disease", "band_origin"], columns="series",
                                    values="mae", observed=True).round(1))
print("\nCholera/AWD outbreak-risk model vs seasonal history (lower Brier / higher AUC = better):")
print(chol_summary[["h", "series", "n", "outbreak_months", "brier", "auc"]].to_string(index=False))
lv = pd.DataFrame(live)
print("\nLive forecast alerts (origin Dec 2025):")
print(lv.groupby(["disease", "horizon_months"]).alert.value_counts().unstack(fill_value=0))
