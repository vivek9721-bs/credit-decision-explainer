"""Stage 2: champion scorecard vs challenger LightGBM.

CHAMPION: a classic points-based scorecard, the model banks actually deploy.
  1. Bin every feature (e.g. EMI burden 0-15%, 15-25%, ...) with monotonic default rates,
     so "more debt" can never earn more points than "less debt".
  2. Replace each bin by its Weight of Evidence: WoE = ln(share of good borrowers in the bin /
     share of bad borrowers in the bin). Positive WoE = safer than average.
  3. Keep features with Information Value (IV) >= 0.02 (IV = how well a feature separates
     good from bad; < 0.02 is useless).
  4. Logistic regression on the WoE values, then scale to points: 600 points = 50:1 odds of
     repaying, and every 20 points doubles the odds (PDO = "points to double the odds").
  Because each feature contributes fixed points, every decision can be explained exactly.

CHALLENGER: LightGBM (gradient-boosted decision trees) on the same features. Usually more
accurate, but each prediction comes from hundreds of trees, so it needs SHAP (an
approximation) to explain it. Comparing both shows what explainability costs in accuracy.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from prepare import FEATURES

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data" / "model_table.parquet"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

CATEGORICAL = {"income_type", "owns_property", "owns_car"}
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)
MISSING = "Missing"


# ---------------------------------------------------------------- binning + WoE
def _monotonic_edges(x: pd.Series, y: pd.Series, max_bins: int = 8, min_share: float = 0.05) -> list[float]:
    """Quantile edges, reducing the number of bins until the default rate is monotonic."""
    for n in range(max_bins, 1, -1):
        edges = np.unique(np.nanquantile(x, np.linspace(0, 1, n + 1)))
        if len(edges) < 3:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        b = pd.cut(x, edges, include_lowest=True)
        g = y.groupby(b, observed=True).agg(["mean", "size"])
        if (g["size"] / len(x) < min_share).any():
            continue
        rates = g["mean"].values
        if np.all(np.diff(rates) >= 0) or np.all(np.diff(rates) <= 0):
            return list(edges)
    return [-np.inf, float(np.nanmedian(x)), np.inf]


def _label(lo: float, hi: float) -> str:
    f = lambda v: f"{v:,.2f}".rstrip("0").rstrip(".")
    if lo == -np.inf:
        return f"< {f(hi)}"
    if hi == np.inf:
        return f">= {f(lo)}"
    return f"{f(lo)} to {f(hi)}"


class Binner:
    def fit(self, df: pd.DataFrame, y: pd.Series, features: list[str]) -> "Binner":
        self.spec, self.woe, self.iv = {}, {}, {}
        total_good, total_bad = (y == 0).sum(), (y == 1).sum()
        for f in features:
            col = df[f]
            if f in CATEGORICAL:
                share = col.value_counts(normalize=True)
                keep = set(share[share >= 0.01].index)
                self.spec[f] = ("cat", keep)
            else:
                notna = col.notna()
                self.spec[f] = ("num", _monotonic_edges(col[notna], y[notna]))
            bins = self.transform_bins(df[[f]])[f]
            tab = pd.crosstab(bins, y)
            good = (tab.get(0, 0) + 0.5) / total_good      # +0.5 avoids log(0) for empty cells
            bad = (tab.get(1, 0) + 0.5) / total_bad
            w = np.log(good / bad)
            self.woe[f] = w.to_dict()
            self.iv[f] = float(((good - bad) * w).sum())
        return self

    def transform_bins(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for f, (kind, rule) in self.spec.items():
            if f not in df:
                continue
            col = df[f]
            if kind == "cat":
                lab = col.where(col.isin(rule), "Other").astype(object)
            else:
                edges = rule
                idx = np.searchsorted(edges, col.values, side="right") - 1
                idx = np.clip(idx, 0, len(edges) - 2)
                lab = pd.Series([_label(edges[i], edges[i + 1]) for i in idx], index=col.index, dtype=object)
            lab = lab.where(col.notna(), MISSING)
            out[f] = lab
        return pd.DataFrame(out, index=df.index)

    def transform_woe(self, df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
        bins = self.transform_bins(df[features])
        return pd.DataFrame({f: bins[f].map(self.woe[f]).fillna(0.0).astype(float) for f in features}, index=df.index)


# ---------------------------------------------------------------- metrics
def metrics(y: np.ndarray, p_bad: np.ndarray) -> dict:
    auc = roc_auc_score(y, p_bad)
    fpr, tpr, _ = roc_curve(y, p_bad)
    return {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(np.max(tpr - fpr)), 4)}


# ---------------------------------------------------------------- scorecard
class Scorecard:
    def __init__(self, binner: Binner, features: list[str], lr: LogisticRegression):
        self.binner, self.features, self.lr = binner, features, lr
        n = len(features)
        # points for each (feature, bin): every feature gets an equal share of the intercept and offset
        self.points = {}
        for f, beta in zip(features, lr.coef_[0]):
            self.points[f] = {b: round(-(beta * w + lr.intercept_[0] / n) * FACTOR + OFFSET / n)
                              for b, w in binner.woe[f].items()}
        # model predicts P(bad); score uses log-odds of good, hence the minus signs above

    def score_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        bins = self.binner.transform_bins(df[self.features])
        pts = pd.DataFrame({f: bins[f].map(self.points[f]).fillna(np.median(list(self.points[f].values())))
                            for f in self.features}, index=df.index)
        pts["score"] = pts[self.features].sum(axis=1)
        return pts

    def p_bad(self, df: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(self.binner.transform_woe(df, self.features))[:, 1]

    def explain(self, row: pd.Series, top: int = 3) -> list[dict]:
        """Reason codes: features where the applicant lost the most points vs the best possible bin."""
        bins = self.binner.transform_bins(row.to_frame().T[self.features]).iloc[0]
        lost = []
        for f in self.features:
            got = self.points[f].get(bins[f], 0)
            best = max(self.points[f].values())
            if best - got > 0:
                lost.append({"feature": f, "label": FEATURES[f][0], "bin": bins[f], "points": got,
                             "best": best, "points_lost": best - got, "value": row[f]})
        return sorted(lost, key=lambda d: -d["points_lost"])[:top]


def train() -> None:
    df = pd.read_parquet(TABLE)
    tr, va, te = (df[df.split == s] for s in ("train", "valid", "test"))
    feats = list(FEATURES)

    binner = Binner().fit(tr, tr["target"], feats)
    iv = dict(sorted(binner.iv.items(), key=lambda kv: -kv[1]))
    selected = [f for f, v in iv.items() if v >= 0.02]
    lr = LogisticRegression(max_iter=1000).fit(binner.transform_woe(tr, selected), tr["target"])
    # keep only features whose coefficient has the expected sign (WoE up -> risk down), then refit
    selected = [f for f, b in zip(selected, lr.coef_[0]) if b < 0]
    lr = LogisticRegression(max_iter=1000).fit(binner.transform_woe(tr, selected), tr["target"])
    sc = Scorecard(binner, selected, lr)

    # challenger
    def lgb_frame(d: pd.DataFrame) -> pd.DataFrame:
        x = d[feats].copy()
        for c in CATEGORICAL:
            x[c] = x[c].astype("category")
        return x
    gbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=200,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
    gbm.fit(lgb_frame(tr), tr["target"], eval_set=[(lgb_frame(va), va["target"])], eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)])

    report = {"iv": {k: round(v, 4) for k, v in iv.items()}, "selected": selected, "models": {}}
    for name, pb in (("scorecard", sc.p_bad), ("lightgbm", lambda d: gbm.predict_proba(lgb_frame(d))[:, 1])):
        report["models"][name] = {s: metrics(d["target"].values, pb(d)) for s, d in (("train", tr), ("valid", va), ("test", te))}
        report["models"][name]["test_thin_file"] = metrics(te[te.thin_file]["target"].values, pb(te[te.thin_file]))
        report["models"][name]["test_thick_file"] = metrics(te[~te.thin_file]["target"].values, pb(te[~te.thin_file]))

    # cut-off: approve 70% of validation applicants (a typical approval rate for unsecured lending)
    va_scores = sc.score_rows(va)["score"]
    cutoff = float(np.quantile(va_scores, 0.30))
    te_scores = sc.score_rows(te)["score"]
    approved = te_scores >= cutoff
    report["cutoff"] = {"score": round(cutoff), "test_approval_rate": round(float(approved.mean()), 4),
                        "bad_rate_all": round(float(te["target"].mean()), 4),
                        "bad_rate_approved": round(float(te.loc[approved, "target"].mean()), 4),
                        "bad_rate_declined": round(float(te.loc[~approved, "target"].mean()), 4)}

    # fairness audit (gender and age are NOT inputs; we check outcomes for disparity)
    te_a = te.assign(approved=approved.values, age_band=pd.cut(te["age_years"], [0, 30, 45, 60, 120],
                                                                labels=["<30", "30-45", "45-60", "60+"]))
    fair = {}
    for col in ("gender", "age_band", "thin_file"):
        g = te_a.groupby(col, observed=True).agg(applicants=("target", "size"), approval_rate=("approved", "mean"),
                                                 actual_default_rate=("target", "mean"))
        fair[col] = {str(k): {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in g.to_dict("index").items()}
    report["fairness"] = fair

    with (ART / "models.pkl").open("wb") as f:
        pickle.dump({"scorecard": sc, "gbm": gbm, "features": feats, "cutoff": cutoff}, f)
    (ART / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("selected", "cutoff")}, indent=1))
    for m, r in report["models"].items():
        print(m, r["test"], "thin:", r["test_thin_file"]["auc"], "thick:", r["test_thick_file"]["auc"])


if __name__ == "__main__":
    # import ourselves as a module so pickled classes are saved as models.Scorecard (not __main__.Scorecard),
    # which the Streamlit app can then load
    import models as _models
    _models.train()
