"""
CLIMA-Sentinel Osun - practice (synthetic) data generator.
PRACTICE DATA ONLY - NOT REAL OSUN DHIS2 OR NiMet DATA.

Produces, for all 30 Osun LGAs, Jan 2018 - Dec 2025:
  1. dhis2_practice_export.csv   - DHIS2-style long format:
       dataelement, period (YYYYMM), orgunit, value
       (Malaria confirmed cases; Diarrhoea <5 yrs; Cholera/AWD suspected)
  2. reporting_rates_practice.csv - expected reports, actual reports,
       reports on time per LGA-month (DHIS2 reporting-rate style)
  3. climate_practice.csv         - LGA-month rainfall (mm), mean max
       temperature (C), relative humidity (%), flood flag
  4. truth_practice.csv           - the "true" counts before data-quality
       problems were injected (only possible with practice data; lets us
       test whether the trust score and adjustment work)

Data-quality problems are deliberately injected (missing months, late
reports, outliers, under-reporting) and are worse in some LGAs, so the
trust score has something real to detect. Re-running with the same SEED
gives identical files.
"""
import numpy as np
import pandas as pd

SEED = 2026
rng = np.random.default_rng(SEED)

LGAS = ["Aiyedaade", "Aiyedire", "Atakumosa East", "Atakumosa West",
        "Boluwaduro", "Boripe", "Ede North", "Ede South", "Egbedore",
        "Ejigbo", "Ife Central", "Ife East", "Ife North", "Ife South",
        "Ifedayo", "Ifelodun", "Ila", "Ilesa East", "Ilesa West",
        "Irepodun", "Irewole", "Isokan", "Iwo", "Obokun", "Odo Otin",
        "Ola Oluwa", "Olorunda", "Oriade", "Orolu", "Osogbo"]
assert len(LGAS) == 30

months = pd.period_range("2018-01", "2025-12", freq="M")
n_m = len(months)
moy = np.array([p.month for p in months])           # month of year
t = np.arange(n_m)

# ---- LGA characteristics -------------------------------------------------
pop = rng.integers(70_000, 420_000, size=30)          # population
facilities = (pop / 9_000).round().astype(int) + rng.integers(3, 10, 30)
# data-quality profile: 0 = good, 1 = poor (some LGAs clearly weak)
dq_weak = rng.beta(1.5, 3.5, size=30)
for name in ["Ifedayo", "Atakumosa East", "Ola Oluwa", "Boluwaduro"]:
    dq_weak[LGAS.index(name)] = rng.uniform(0.65, 0.85)
for name in ["Osogbo", "Ife Central", "Ilesa West"]:
    dq_weak[LGAS.index(name)] = rng.uniform(0.05, 0.15)
flood_prone = rng.random(30) < 0.35

# ---- Climate (bimodal rainy season typical of SW Nigeria) ----------------
clim_rows, truth_rows = [], []
for i, lga in enumerate(LGAS):
    # rainfall: peaks ~June and ~September, "August break" dip
    base = (40 + 150 * np.exp(-((moy - 6) ** 2) / 3.0)
            + 140 * np.exp(-((moy - 9.3) ** 2) / 2.0))
    year_eff = rng.normal(1.0, 0.15, size=8).repeat(12)
    rain = np.clip(base * year_eff * rng.lognormal(0, 0.25, n_m)
                   * rng.uniform(0.9, 1.1), 0, None)
    rain[(moy == 12) | (moy == 1)] *= rng.uniform(0, 0.3,
                                                 ((moy == 12) | (moy == 1)).sum())
    tmax = 33.5 - 3.2 * np.exp(-((moy - 8) ** 2) / 4.0) \
        + 0.025 * t / 12 + rng.normal(0, 0.6, n_m)
    rh = np.clip(55 + 0.12 * rain + rng.normal(0, 4, n_m), 35, 95)
    flood = ((rain > np.percentile(rain, 92)) & flood_prone[i]).astype(int)

    # ---- true disease counts (lagged climate effects) --------------------
    rain_l1 = np.roll(rain, 1); rain_l1[0] = rain[0]
    rain_l2 = np.roll(rain, 2); rain_l2[:2] = rain[:2]
    tmax_l1 = np.roll(tmax, 1); tmax_l1[0] = tmax[0]
    flood_l0 = flood

    lp_mal = (np.log(pop[i] / 1000) + 0.6
              + 0.0045 * rain_l1 + 0.0030 * rain_l2
              - 0.020 * (tmax_l1 - 31) ** 2 + 0.03 * t / 12)
    mal = rng.negative_binomial(8, 8 / (8 + np.exp(lp_mal)))

    lp_dia = (np.log(pop[i] / 1000) - 0.9
              + 0.0035 * rain + 0.0020 * rain_l1 + 0.45 * flood_l0)
    dia = rng.negative_binomial(6, 6 / (6 + np.exp(lp_dia)))

    lp_chol = (-4.2 + 0.010 * rain + 1.6 * flood_l0
               + (1.2 if flood_prone[i] else 0))
    chol = rng.poisson(np.exp(lp_chol))
    # rare outbreak bursts after floods (cholera is bursty)
    for k in np.where(flood_l0 == 1)[0]:
        if rng.random() < 0.35:
            burst = rng.integers(8, 60)
            chol[k] += burst
            if k + 1 < n_m:
                chol[k + 1] += int(burst * rng.uniform(0.3, 0.9))

    for k, p in enumerate(months):
        per = p.strftime("%Y%m")
        clim_rows.append([lga, per, round(rain[k], 1), round(tmax[k], 1),
                          round(rh[k], 1), flood[k]])
        truth_rows += [[lga, per, "Malaria confirmed cases", mal[k]],
                       [lga, per, "Diarrhoea cases <5 yrs", dia[k]],
                       [lga, per, "Cholera/AWD suspected cases", chol[k]]]

climate = pd.DataFrame(clim_rows, columns=["orgunit", "period", "rainfall_mm",
                                           "tmax_c", "rel_humidity_pct",
                                           "flood_event"])
truth = pd.DataFrame(truth_rows, columns=["orgunit", "period",
                                          "dataelement", "value"])

# ---- Reporting and data-quality problems ---------------------------------
rr_rows, export_rows = [], []
for i, lga in enumerate(LGAS):
    w = dq_weak[i]
    # reporting improves slowly over time
    improve = np.linspace(0, 0.15, n_m)
    p_report = np.clip(0.97 - 0.45 * w + improve * w, 0.3, 0.99)
    p_ontime = np.clip(0.90 - 0.55 * w + improve, 0.2, 0.98)
    for k, p in enumerate(months):
        per = p.strftime("%Y%m")
        exp_r = facilities[i]
        act = rng.binomial(exp_r, p_report[k])
        ontime = rng.binomial(act, p_ontime[k])
        rr_rows.append([lga, per, exp_r, act, ontime])
        frac = act / exp_r
        for de in ["Malaria confirmed cases", "Diarrhoea cases <5 yrs",
                   "Cholera/AWD suspected cases"]:
            true_v = truth.loc[(truth.orgunit == lga) & (truth.period == per)
                               & (truth.dataelement == de), "value"].iat[0]
            # whole LGA-month missing in DHIS2
            if act == 0 or rng.random() < 0.06 * w:
                continue
            # value only reflects reporting facilities (+ register-DHIS2 mismatch)
            v = true_v * frac * rng.normal(1 - 0.12 * w, 0.05 + 0.10 * w)
            # outliers: typing errors (extra digit) or copy-forward
            r = rng.random()
            if r < 0.012 * (1 + 3 * w):
                v = v * 10 if v > 0 else rng.integers(50, 300)
            elif r < 0.02 * (1 + 3 * w) and export_rows:
                prev = [e for e in export_rows if e[0] == de and e[2] == lga]
                if prev:
                    v = prev[-1][3]
            export_rows.append([de, per, lga, max(0, int(round(v)))])

export = pd.DataFrame(export_rows, columns=["dataelement", "period",
                                            "orgunit", "value"])
rates = pd.DataFrame(rr_rows, columns=["orgunit", "period",
                                       "expected_reports", "actual_reports",
                                       "reports_on_time"])

out = "/home/claude/clima/data/"
import os; os.makedirs(out, exist_ok=True)
export.to_csv(out + "dhis2_practice_export.csv", index=False)
rates.to_csv(out + "reporting_rates_practice.csv", index=False)
climate.to_csv(out + "climate_practice.csv", index=False)
truth.to_csv(out + "truth_practice.csv", index=False)

print("Rows - export:", len(export), "| rates:", len(rates),
      "| climate:", len(climate), "| truth:", len(truth))
print("\nMissing LGA-month-element cells:",
      len(truth) - len(export), f"({(1 - len(export)/len(truth)):.1%})")
print("\nMean reporting completeness by LGA (lowest 5):")
rates["compl"] = rates.actual_reports / rates.expected_reports
print(rates.groupby("orgunit").compl.mean().sort_values().head().round(2))
print("\nAnnual totals (true):")
truth["year"] = truth.period.str[:4]
print(truth.pivot_table(index="year", columns="dataelement",
                        values="value", aggfunc="sum"))
