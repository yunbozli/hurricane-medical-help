"""
Expected federal medical help model (fix 1, Dec 19, 2026). Rules fixed before looking at results.

Model (two-part / hurdle; replaces a one-part ridge on log(1 + dollars) (Spearman 0.46, AUC 0.75) that flagged no rows; it was
       replaced after that result was seen and before any list was read; the change is reported):
       part 1  logistic regression: chance of any federal medical (ESF-8) mission
       part 2  ridge regression on rows with a mission: log mission dollars
       expected dollars = chance x exp(predicted log dollars)
       Features (both parts): log(1 + medical exposure), log Hazus economic loss, near-land max wind, log declared counties.
       Medical exposure = emPOWER power-dependent residents x share of households in Hazus-damaged homes (run_medical_exposure.py).
Test:  leave-one-storm-out (every state of a storm hidden together), so each storm-state's EXPECTED help comes from other storms.
Compared with: guess the average; economic loss only.
UNDER-SERVED: expected help >= $100,000 AND actual help < 10% of expected.   (also listed: OVER-SERVED, actual > 10x expected,
              when actual >= $100,000)   Candidates for review, not findings.
Rows: storm-states with emPOWER (2016 on) and a Hazus run. Output: results_expected_help/
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_expected_help")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)

d = pd.read_csv(os.path.join(HERE, "results_medical", "medical_exposure_by_storm_state.csv"))
m = pd.read_csv(os.path.join(HERE, "master_storm_state.csv"))
d = d.merge(m[["storm", "year", "state", "hazus_EconLoss", "near_land_max_wind_kt", "declared_counties", "medical_support"]],
            on=["storm", "year", "state"], how="left")
d["storm_id"] = d.storm + "_" + d.year.astype(str)
d["log_exposed"] = np.log1p(d.exposed)
d["log_econ_loss"] = np.log1p(d.hazus_EconLoss)
d["log_counties"] = np.log1p(d.declared_counties)
d["y"] = np.log1p(d.esf8_dollars)
FEAT = ["log_exposed", "log_econ_loss", "near_land_max_wind_kt", "log_counties"]


from sklearn.linear_model import LogisticRegression


def loso(features, kind="model"):
    """Leave-one-storm-out expected log(1 + dollars) from the two-part model (or a training-mean guess)."""
    p = pd.Series(np.nan, index=d.index); pr = pd.Series(np.nan, index=d.index)
    for sid in d.storm_id.unique():
        t = d.storm_id == sid
        tr = d[~t]
        if kind == "mean":
            p[t] = np.log1p(tr.esf8_dollars.mean()); pr[t] = tr.medical_support.mean(); continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(tr[features], tr.medical_support)
        pos = tr[tr.esf8_dollars > 0]
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(pos[features], np.log(pos.esf8_dollars))
        prob = clf.predict_proba(d.loc[t, features])[:, 1]
        pr[t] = prob
        p[t] = np.log1p(prob * np.exp(reg.predict(d.loc[t, features])))
    return p, pr


d["pred"], d["prob"] = loso(FEAT)
d["pred_econ"], d["prob_econ"] = loso(["log_econ_loss"])
d["pred_mean"], d["prob_mean"] = loso(FEAT, "mean")


def boot(fn, n=2000):
    st = d.storm_id.unique(); v = []
    for _ in range(n):
        idx = np.concatenate([np.where(d.storm_id.values == s)[0] for s in RNG.choice(st, len(st))])
        try: v.append(fn(idx))
        except ValueError: pass
    return np.percentile(v, [2.5, 97.5])


rows = []
for name, c in [("Expected-help model (exposure + damage + storm)", "pred"), ("Economic loss only", "pred_econ"), ("Guess the average", "pred_mean")]:
    rho = spearmanr(d.y, d[c])[0] if d[c].nunique() > 1 else np.nan
    pc = c.replace("pred", "prob")
    auc = roc_auc_score(d.medical_support, d[pc]) if d[pc].nunique() > 1 else 0.5
    lo, hi = boot(lambda i: spearmanr(d.y.values[i], d[c].values[i])[0]) if d[c].nunique() > 1 else (np.nan, np.nan)
    rows.append({"model": name, "rows": len(d), "storms": d.storm_id.nunique(), "spearman_dollars": round(rho, 3),
                 "spearman_95%_low": round(lo, 3), "spearman_95%_high": round(hi, 3), "AUC_any_mission": round(auc, 3),
                 "MAE_log_dollars": round(np.mean(np.abs(d.y - d[c])), 2)})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "expected_help_model.csv"), index=False)

c1 = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(d[FEAT], d.medical_support)[-1].coef_[0]
pos = d[d.esf8_dollars > 0]
c2 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(pos[FEAT], np.log(pos.esf8_dollars))[-1].coef_
coefs = pd.DataFrame({"part1_chance_of_mission": c1, "part2_log_dollars_if_mission": c2}, index=FEAT).round(2)
coefs.to_csv(os.path.join(OUT, "expected_help_coefficients.csv"))

d["expected_dollars"] = np.expm1(d.pred).clip(lower=0)
d["shortfall"] = d.expected_dollars - d.esf8_dollars
d["under_served"] = ((d.expected_dollars >= 1e5) & (d.esf8_dollars < 0.1 * d.expected_dollars)).astype(int)
d["over_served"] = ((d.esf8_dollars >= 1e5) & (d.esf8_dollars > 10 * d.expected_dollars)).astype(int)
cols = ["storm", "year", "state", "exposed", "esf8_dollars", "expected_dollars", "shortfall", "esf8_records", "survivor_applications",
        "under_served", "over_served"]
d.sort_values("shortfall", ascending=False)[cols].round(0).to_csv(os.path.join(OUT, "expected_vs_actual.csv"), index=False)

# Shows: Expected vs actual federal medical help: scatter, expected ESF-8 dollars (held-out storm) across, actual up, log scales, $0 band
#        at the bottom, 63 storm-states 2016-2022; under-served (orange) got under 10% of an expected $100,000+.
# Methods:
# 1. Rows: storm-states with emPOWER and Hazus (63). Exposure from run_medical_exposure.py.
# 2. Expected = two-part model: chance of any mission (logistic) x dollars if a mission (ridge on log dollars), both on log exposure,
#    log Hazus economic loss, near-land wind and log declared counties, trained with the row's whole storm left out.
# 3. Actual = net ESF-8 mission dollars (FEMA Mission Assignments); $0 rows drawn on a band at the bottom.
# 4. Dashed line = actual equals expected; dotted = 10x above and below. Under-served = expected >= $100,000 and actual < 10% of it;
#    the 6 largest shortfalls are labelled.
fig, ax = plt.subplots(figsize=(7, 5.2))
floor = 3e2
ya = d.esf8_dollars.where(d.esf8_dollars > 0, floor)
xa = d.expected_dollars.clip(lower=floor)
col = np.where(d.under_served == 1, "#d9822b", np.where(d.over_served == 1, "#6a51a3", "#2f6db5"))
ax.scatter(xa, ya, c=col, s=40, edgecolors="white", zorder=3)
lim = [floor * 0.5, max(xa.max(), ya.max()) * 3]
ax.plot(lim, lim, "--", c="grey", lw=0.9); ax.plot(lim, [v * 10 for v in lim], ":", c="grey", lw=0.7); ax.plot(lim, [v / 10 for v in lim], ":", c="grey", lw=0.7)
lab0 = d[d.under_served == 1].sort_values("expected_dollars")
lab0 = lab0[lab0.shortfall.rank(ascending=False) <= 6]          # label the 6 biggest shortfalls; the full list is in the table
for k, (_, r) in enumerate(lab0.iterrows()):
    ax.annotate(f"{r.storm.title()}-{r.state} {r.year}", (r.expected_dollars, floor), fontsize=6.5, ha="right" if k % 2 else "left",
                xytext=(0, 22 + 16 * k), textcoords="offset points", arrowprops=dict(arrowstyle="-", lw=0.4, color="grey"))
for _, r in d[(d.over_served == 1) | (d.esf8_dollars > 2e7)].iterrows():
    ax.annotate(f"{r.storm.title()}-{r.state} {r.year}", (max(r.expected_dollars, floor), r.esf8_dollars), fontsize=6.5,
                xytext=(3, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.axhline(floor * 2.5, c="lightgrey", lw=0.8)
ax.text(lim[0] * 1.3, floor * 0.62, "no federal medical mission ($0)", fontsize=7, color="grey")
ax.set_xlabel("Expected federal medical dollars (model, storm held out)")
ax.set_ylabel("Actual federal medical (ESF-8) dollars")
ax.set_title("Expected vs. actual federal medical help, hurricanes 2016-2022")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", c=c, label=l) for c, l in
                   [("#2f6db5", "about as expected"), ("#d9822b", "under-served (<10% of expected)"), ("#6a51a3", "over 10x expected")]],
          fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "expected_vs_actual_help.png"), dpi=170); plt.close(fig)

# Robustness (added with the two-part change): which flags also appear when the expected value comes from economic loss alone
d["expected_econ_only"] = np.expm1(d.pred_econ).clip(lower=0)
d["under_served_econ_only"] = ((d.expected_econ_only >= 1e5) & (d.esf8_dollars < 0.1 * d.expected_econ_only)).astype(int)
d[["storm", "year", "state", "under_served", "under_served_econ_only"]].query("under_served == 1 or under_served_econ_only == 1").to_csv(
    os.path.join(OUT, "flags_full_vs_econ_only.csv"), index=False)
print("flagged by full model:", d.under_served.sum(), " by econ-only:", d.under_served_econ_only.sum(),
      " by both:", int(((d.under_served == 1) & (d.under_served_econ_only == 1)).sum()))
print("full-model flags NOT flagged by econ-only:", d[(d.under_served == 1) & (d.under_served_econ_only == 0)].apply(lambda r: f"{r.storm} {r.state}", axis=1).tolist())
print("rows:", len(d), "with mission:", int(d.medical_support.sum()), "storms:", d.storm_id.nunique())
pd.set_option("display.width", 220)
print(res.to_string(index=False)); print(); print(coefs.to_string()); print()
print("UNDER-SERVED:"); print(d[d.under_served == 1].sort_values("shortfall", ascending=False)[cols].round(0).to_string(index=False)); print()
print("OVER-SERVED:"); print(d[d.over_served == 1][cols].round(0).to_string(index=False))
