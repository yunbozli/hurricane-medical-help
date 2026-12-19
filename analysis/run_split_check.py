"""
Supplementary check (Dec 19): repeated 80/20 train-test splits, grouped by storm, for the expected-help model.
The main test stays leave-one-storm-out; this asks whether a conventional held-out test set gives the same picture.
Rules fixed before running: 500 random splits; about 80% of storms train / 20% of storms test (all states of a storm on one side);
same two-part model and inputs as run_expected_help.py; skip a split if its test set has no mission or only missions (AUC undefined).
Also reports, at the fixed 0.5 cutoff on part 1 (chance of any mission): accuracy, precision, recall, specificity, false positives and
false negatives, for the 80/20 splits (pooled over all test sets) and for the main leave-one-storm-out test.
Outputs: results_expected_help/split_80_20_check.csv, results_expected_help/accuracy_metrics.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, "results_medical", "medical_exposure_by_storm_state.csv"))
m = pd.read_csv(os.path.join(HERE, "master_storm_state.csv"))
d = d.merge(m[["storm", "year", "state", "hazus_EconLoss", "near_land_max_wind_kt", "declared_counties", "medical_support"]],
            on=["storm", "year", "state"], how="left")
d["storm_id"] = d.storm + "_" + d.year.astype(str)
d["log_exposed"] = np.log1p(d.exposed); d["log_econ_loss"] = np.log1p(d.hazus_EconLoss); d["log_counties"] = np.log1p(d.declared_counties)
d["y"] = np.log1p(d.esf8_dollars)
FULL = ["log_exposed", "log_econ_loss", "near_land_max_wind_kt", "log_counties"]


def fit_predict(tr, te, feats):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(tr[feats], tr.medical_support)
    pos = tr[tr.esf8_dollars > 0]
    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(pos[feats], np.log(pos.esf8_dollars))
    prob = clf.predict_proba(te[feats])[:, 1]
    return prob, np.log1p(prob * np.exp(reg.predict(te[feats])))


def conf(y, prob):
    p = (prob >= 0.5).astype(int); y = np.asarray(y)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, accuracy=round((tp + tn) / len(y), 3), precision=round(tp / (tp + fp), 3) if tp + fp else np.nan,
                recall=round(tp / (tp + fn), 3) if tp + fn else np.nan, specificity=round(tn / (tn + fp), 3) if tn + fp else np.nan)


rows = []
gss = GroupShuffleSplit(n_splits=500, test_size=0.2, random_state=0)
for k, (a, b) in enumerate(gss.split(d, groups=d.storm_id)):
    tr, te = d.iloc[a], d.iloc[b]
    if te.medical_support.nunique() < 2 or tr[tr.esf8_dollars > 0].shape[0] < 3:
        continue
    for name, feats in [("model", FULL), ("econ_only", ["log_econ_loss"])]:
        prob, pred = fit_predict(tr, te, feats)
        rows.append({"split": k, "method": name, "test_rows": len(te), "test_missions": int(te.medical_support.sum()),
                     "spearman": spearmanr(te.y, pred)[0], "auc": roc_auc_score(te.medical_support, prob),
                     "mae_log_dollars": float(np.mean(np.abs(te.y - pred))), **conf(te.medical_support, prob)})
r = pd.DataFrame(rows)
r.to_csv(os.path.join(HERE, "results_expected_help", "split_80_20_check.csv"), index=False)
s = r.groupby("method").agg(splits=("split", "count"), test_rows=("test_rows", "median"), test_missions=("test_missions", "median"),
                            spearman_median=("spearman", "median"), spearman_p5=("spearman", lambda v: v.quantile(.05)),
                            spearman_p95=("spearman", lambda v: v.quantile(.95)), auc_median=("auc", "median"),
                            auc_p5=("auc", lambda v: v.quantile(.05)), auc_p95=("auc", lambda v: v.quantile(.95))).round(3)
w = r.pivot(index="split", columns="method", values="spearman")
print(s.to_string())
print("splits where model beats econ-only on Spearman:", round((w.model > w.econ_only).mean(), 3))
print("skipped splits:", 500 - r.split.nunique())
acc = []
for name in ["model", "econ_only"]:
    q = r[r.method == name]
    tp, fp, fn, tn = q.TP.sum(), q.FP.sum(), q.FN.sum(), q.TN.sum()
    acc.append({"test": "80/20 splits (pooled, 500 test sets)", "method": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "accuracy": round((tp + tn) / (tp + fp + fn + tn), 3), "precision": round(tp / (tp + fp), 3), "recall": round(tp / (tp + fn), 3),
                "specificity": round(tn / (tn + fp), 3), "spearman_median": round(q.spearman.median(), 3), "auc_median": round(q.auc.median(), 3),
                "mae_log_dollars_median": round(q.mae_log_dollars.median(), 2)})
# main test: leave one storm out
for name, feats in [("model", FULL), ("econ_only", ["log_econ_loss"])]:
    prob = pd.Series(np.nan, index=d.index); pred = pd.Series(np.nan, index=d.index)
    for sid in d.storm_id.unique():
        t = d.storm_id == sid
        pr, pd_ = fit_predict(d[~t], d[t], feats); prob[t] = pr; pred[t] = pd_
    acc.append({"test": "leave one storm out (main)", "method": name, **conf(d.medical_support, prob.values),
                "spearman_median": round(spearmanr(d.y, pred)[0], 3), "auc_median": round(roc_auc_score(d.medical_support, prob), 3),
                "mae_log_dollars_median": round(float(np.mean(np.abs(d.y - pred))), 2)})
acc = pd.DataFrame(acc)
acc.to_csv(os.path.join(HERE, "results_expected_help", "accuracy_metrics.csv"), index=False)
pd.set_option("display.width", 250)
print(acc.to_string(index=False))
