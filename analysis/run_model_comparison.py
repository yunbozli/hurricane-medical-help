"""
Model comparison (Dec 19). Does a fancier model do better than our two-part linear model? The main model is NOT changed by this.
Rules fixed before running:
  Same 63 storm-states, same 4 inputs, same two-part structure (chance of any ESF-8 mission x dollars if sent), same tests.
  A  Main model: logistic regression (balanced, C=1) x ridge (alpha=1) on log dollars.
  B  Main model + smearing correction (Duan): part-2 dollars x mean(exp(training residuals)). Changes dollar levels, not rankings.
  C  Random forests: classifier (300 trees, min leaf 3, balanced) x regressor (300 trees, min leaf 3) on log dollars.
  D  Gradient boosting: classifier (100 trees, depth 2, rate 0.1, balanced sample weights) x regressor (same) on log dollars.
  E  Economic loss alone (two-part linear, 1 input): the simple rule we already compare with.
Tests: leave one storm out (main), and 200 random 80/20 splits grouped by storm (same splits for every model).
Metrics: Spearman (expected vs actual dollars), AUC, and at the 0.5 cutoff accuracy, precision, recall, false positive rate;
         number of flags (expected >= $100k and actual < 10% of it) in the leave-one-storm-out test.
Output: results_expected_help/model_comparison.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, "results_medical", "medical_exposure_by_storm_state.csv"))
m = pd.read_csv(os.path.join(HERE, "master_storm_state.csv"))
d = d.merge(m[["storm", "year", "state", "hazus_EconLoss", "near_land_max_wind_kt", "declared_counties", "medical_support"]],
            on=["storm", "year", "state"], how="left")
d["storm_id"] = d.storm + "_" + d.year.astype(str)
d["log_exposed"] = np.log1p(d.exposed); d["log_econ_loss"] = np.log1p(d.hazus_EconLoss); d["log_counties"] = np.log1p(d.declared_counties)
FULL = ["log_exposed", "log_econ_loss", "near_land_max_wind_kt", "log_counties"]


def fit_predict(kind, tr, te):
    feats = ["log_econ_loss"] if kind == "E" else FULL
    pos = tr[tr.esf8_dollars > 0]; ylog = np.log(pos.esf8_dollars)
    if kind in "ABE":
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(tr[feats], tr.medical_support)
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(pos[feats], ylog)
    elif kind == "C":
        clf = RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(tr[feats], tr.medical_support)
        reg = RandomForestRegressor(300, min_samples_leaf=3, random_state=0).fit(pos[feats], ylog)
    else:
        clf = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.1, random_state=0).fit(
            tr[feats], tr.medical_support, sample_weight=compute_sample_weight("balanced", tr.medical_support))
        reg = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.1, random_state=0).fit(pos[feats], ylog)
    prob = clf.predict_proba(te[feats])[:, 1]
    dollars = np.exp(reg.predict(te[feats]))
    if kind == "B":
        dollars = dollars * np.mean(np.exp(ylog - reg.predict(pos[feats])))
    return prob, prob * dollars


def score(y, dollars, prob, expected):
    p = prob >= 0.5
    tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum()); tn = int((~p & (y == 0)).sum())
    return dict(spearman=spearmanr(np.log1p(dollars), np.log1p(expected))[0], auc=roc_auc_score(y, prob), accuracy=(tp + tn) / len(y),
                precision=tp / (tp + fp) if tp + fp else np.nan, recall=tp / (tp + fn), fpr=fp / (fp + tn))


NAMES = {"A": "Main: logistic x ridge", "B": "Main + smearing correction", "C": "Random forests", "D": "Gradient boosting", "E": "Economic loss alone"}
rows = []
for k in "ABCDE":
    prob = np.zeros(len(d)); exp_ = np.zeros(len(d))
    for sid in d.storm_id.unique():
        t = (d.storm_id == sid).values
        prob[t], exp_[t] = fit_predict(k, d[~t], d[t])
    s = score(d.medical_support.values, d.esf8_dollars.values, prob, exp_)
    flags = int(((exp_ >= 1e5) & (d.esf8_dollars.values < 0.1 * exp_)).sum())
    rows.append({"model": NAMES[k], "test": "leave one storm out", **{a: round(b, 3) for a, b in s.items()}, "flags": flags})

gss = GroupShuffleSplit(n_splits=200, test_size=0.2, random_state=0)
splits = [(a, b) for a, b in gss.split(d, groups=d.storm_id) if d.iloc[b].medical_support.nunique() == 2]
for k in "ABCDE":
    sc = []
    for a, b in splits:
        tr, te = d.iloc[a], d.iloc[b]
        prob, exp_ = fit_predict(k, tr, te)
        sc.append(score(te.medical_support.values, te.esf8_dollars.values, prob, exp_))
    sc = pd.DataFrame(sc)
    rows.append({"model": NAMES[k], "test": f"{len(splits)} random 80/20 splits (median)", **sc.median().round(3).to_dict(), "flags": np.nan})

r = pd.DataFrame(rows)
r.to_csv(os.path.join(HERE, "results_expected_help", "model_comparison.csv"), index=False)
pd.set_option("display.width", 250)
print(r.to_string(index=False))
