"""Stage 4: model validation pack for the champion scorecard.

The checks a bank's model-validation team runs before a scorecard goes live:

1. Feature checks   IV of every candidate, correlation between WoE features, VIF (multicollinearity)
                    and coefficient p-values of the final model.
2. Rank ordering    decile (gains) table on the test set: does the default rate fall steadily as the
                    score rises, and what share of all defaults sits in the riskiest deciles?
3. Calibration      predicted default probability vs actual default rate per decile.
4. Stability        PSI (population stability index) of the score and CSI of each feature between the
                    development (train) and test populations.
5. Reject inference the data only contains loans that were granted. We simulate an old policy that
                    declined 30% of applicants, hide their outcomes, and compare
                      a) a model trained on approved loans only ("known good/bad")
                      b) the same model plus fuzzy-augmentation reject inference
                      b2) fuzzy augmentation with a 1.5x expert uplift on the rejects' default probability
                      c) an oracle trained on everyone (impossible in real life; the benchmark)
                    on the full through-the-door test population.

Writes artifacts/validation.json. Run after models.py.
"""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

import models  # noqa: F401  (needed so pickle can find models.Scorecard / models.Binner)
from models import Binner, Scorecard, metrics
from prepare import FEATURES

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
TABLE = ROOT / "data" / "model_table.parquet"


# ---------------------------------------------------------------- 1. feature checks
def vif(x: pd.DataFrame) -> dict:
    """VIF_j = 1 / (1 - R^2_j), R^2_j from regressing feature j on all the others. 1 = no overlap."""
    out = {}
    for c in x.columns:
        others = np.column_stack([np.ones(len(x)), x.drop(columns=c).values])
        beta, *_ = np.linalg.lstsq(others, x[c].values, rcond=None)
        resid = x[c].values - others @ beta
        r2 = 1 - resid.var() / x[c].values.var()
        out[c] = round(float(1 / (1 - r2)), 3)
    return out


def pvalues(lr: LogisticRegression, x: pd.DataFrame) -> dict:
    """Wald p-values from the inverse Fisher information (X' W X)^-1."""
    X = np.column_stack([np.ones(len(x)), x.values])
    p = lr.predict_proba(x)[:, 1]
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    se = np.sqrt(np.diag(cov))[1:]
    z = lr.coef_[0] / se
    return {c: {"coef": round(float(b), 4), "se": round(float(s), 4), "z": round(float(zz), 1),
                "p_value": float(f"{2 * stats.norm.sf(abs(zz)):.2e}")}
            for c, b, s, zz in zip(x.columns, lr.coef_[0], se, z)}


# ---------------------------------------------------------------- 2/3. deciles + calibration
def decile_table(score: pd.Series, y: pd.Series, p_bad: np.ndarray) -> list[dict]:
    d = pd.DataFrame({"score": score.values, "y": y.values, "p": p_bad})
    d["decile"] = pd.qcut(d["score"].rank(method="first"), 10, labels=range(1, 11))  # 1 = riskiest
    g = d.groupby("decile", observed=True).agg(min_score=("score", "min"), max_score=("score", "max"),
                                               applicants=("y", "size"), bads=("y", "sum"),
                                               predicted_pd=("p", "mean"))
    g["bad_rate"] = g["bads"] / g["applicants"]
    g["cum_bads_captured"] = g["bads"].cumsum() / g["bads"].sum()
    goods = g["applicants"] - g["bads"]
    g["ks"] = g["cum_bads_captured"] - goods.cumsum() / goods.sum()
    return [{"decile": int(k), **{c: (round(float(v), 4) if isinstance(v, float) else int(v)) for c, v in r.items()}}
            for k, r in g.iterrows()]


# ---------------------------------------------------------------- 4. stability
def psi(expected: pd.Series, actual: pd.Series, edges: np.ndarray | None = None) -> float:
    """PSI = sum (a% - e%) * ln(a% / e%). < 0.10 stable, 0.10-0.25 watch, > 0.25 shifted."""
    if edges is None:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return round(float(((a - e) * np.log(a / e)).sum()), 4)


def csi(dev_bins: pd.Series, new_bins: pd.Series) -> float:
    """Characteristic stability: PSI computed on a feature's scorecard bins."""
    e = dev_bins.value_counts(normalize=True)
    a = new_bins.value_counts(normalize=True).reindex(e.index, fill_value=0)
    e, a = e + 1e-6, a + 1e-6
    return round(float(((a - e) * np.log(a / e)).sum()), 4)


# ---------------------------------------------------------------- 5. reject inference
def fit_scorecard(df: pd.DataFrame, feats: list[str], weight: pd.Series | None = None,
                  binner: Binner | None = None) -> Scorecard:
    """Fit WoE + logistic regression. With weights, WoE is recomputed from weighted counts on the
    given binner's bins (bins stay those of the known good/bad sample)."""
    if binner is None:
        binner = Binner().fit(df, df["target"], feats)
    if weight is not None:
        binner = copy.deepcopy(binner)
        bins = binner.transform_bins(df[feats])
        w, y = weight.values, df["target"].values
        tg, tb = w[y == 0].sum(), w[y == 1].sum()
        for f in feats:
            t = pd.DataFrame({"b": bins[f].values, "g": w * (y == 0), "d": w * (y == 1)}).groupby("b")[["g", "d"]].sum()
            woe = np.log(((t["g"] + 0.5) / tg) / ((t["d"] + 0.5) / tb))
            binner.woe[f] = woe.to_dict()
    lr = LogisticRegression(max_iter=1000).fit(binner.transform_woe(df, feats), df["target"],
                                               sample_weight=None if weight is None else weight.values)
    return Scorecard(binner, feats, lr)


UPLIFT = 1.5


def reject_inference(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], decline_share: float = 0.30) -> dict:
    rng = np.random.default_rng(0)

    def old_policy(d: pd.DataFrame) -> pd.Series:
        # an imperfect older rule: bureau score with noise; missing score counted as low.
        s = d["bureau_score"].fillna(d["bureau_score"].quantile(0.1)) + rng.normal(0, 0.08, len(d))
        return s >= np.quantile(s, decline_share)

    acc_tr = old_policy(tr)
    acc_te = old_policy(te)
    accepts, rejects = tr[acc_tr], tr[~acc_tr]

    kgb = fit_scorecard(accepts, feats)                                    # a) known good/bad only
    p_rej = kgb.p_bad(rejects)                                             # b) fuzzy augmentation:
    aug = pd.concat([accepts, rejects.assign(target=1), rejects.assign(target=0)])   # each reject = part bad, part good
    w = pd.Series(np.r_[np.ones(len(accepts)), p_rej, 1 - p_rej], index=aug.index)
    fuzzy = fit_scorecard(aug, feats, weight=w, binner=kgb.binner)
    # b2) same, but with the common expert assumption that a declined applicant is riskier than an
    #     approved one with the same score (uplift factor), instead of trusting the biased model's PD
    p_up = np.clip(p_rej * UPLIFT, 0, 1)
    w_up = pd.Series(np.r_[np.ones(len(accepts)), p_up, 1 - p_up], index=aug.index)
    uplift = fit_scorecard(aug, feats, weight=w_up, binner=kgb.binner)
    oracle = fit_scorecard(tr, feats)                                      # c) everyone (benchmark)

    out = {"setup": {"old_policy_declined": round(float(1 - acc_tr.mean()), 3),
                     "train_accepts": int(len(accepts)), "train_rejects_outcome_hidden": int(len(rejects)),
                     "bad_rate_accepts": round(float(accepts["target"].mean()), 4),
                     "bad_rate_rejects_true": round(float(rejects["target"].mean()), 4)},
           "models": {}}
    rej_te = te[~acc_te]
    for name, m in (("known_good_bad", kgb), ("fuzzy_augmentation", fuzzy),
                    (f"fuzzy_with_{UPLIFT}x_uplift", uplift), ("oracle_all_applicants", oracle)):
        p_all, p_rej_te = m.p_bad(te), m.p_bad(rej_te)
        out["models"][name] = {
            "gini_through_the_door": metrics(te["target"].values, p_all)["gini"],
            "gini_old_rejects_only": metrics(rej_te["target"].values, p_rej_te)["gini"],
            "predicted_bad_rate_old_rejects": round(float(p_rej_te.mean()), 4),
            "actual_bad_rate_old_rejects": round(float(rej_te["target"].mean()), 4),
            "predicted_bad_rate_all": round(float(p_all.mean()), 4),
            "actual_bad_rate_all": round(float(te["target"].mean()), 4),
        }
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    m = pickle.load((ART / "models.pkl").open("rb"))
    sc: Scorecard = m["scorecard"]
    df = pd.read_parquet(TABLE)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    sel = sc.features
    report = json.loads((ART / "report.json").read_text(encoding="utf-8"))

    # 1. feature checks
    woe_tr = sc.binner.transform_woe(tr, list(FEATURES))
    corr = woe_tr.corr().abs()
    pairs = [{"a": a, "b": b, "abs_corr": round(float(corr.loc[a, b]), 3)}
             for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:] if corr.loc[a, b] > 0.5]
    funnel = [
        {"step": "Candidate features", "n": len(FEATURES)},
        {"step": "Information Value >= 0.02", "n": sum(v >= 0.02 for v in report["iv"].values())},
        {"step": "Coefficient sign matches WoE (no collinearity flip)", "n": len(sel)},
    ]
    feature_checks = {
        "funnel": funnel,
        "iv": report["iv"],
        "high_corr_pairs_over_0_5": sorted(pairs, key=lambda d: -d["abs_corr"]),
        "max_abs_corr_selected": round(float(corr.loc[sel, sel].where(~np.eye(len(sel), dtype=bool)).max().max()), 3),
        "vif_selected": vif(sc.binner.transform_woe(tr, sel)),
        "coefficients": pvalues(sc.lr, sc.binner.transform_woe(tr, sel)),
        "bads_per_feature": int(tr["target"].sum() / len(sel)),
    }

    # 2/3. deciles + calibration
    s_te = sc.score_rows(te)["score"]
    p_te = sc.p_bad(te)
    deciles = decile_table(s_te, te["target"], p_te)
    calib = {"brier": round(float(np.mean((p_te - te["target"].values) ** 2)), 4),
             "mean_predicted": round(float(p_te.mean()), 4), "actual": round(float(te["target"].mean()), 4),
             "max_abs_decile_gap_pts": round(max(abs(d["predicted_pd"] - d["bad_rate"]) for d in deciles) * 100, 2)}
    rank_ok = all(deciles[i]["bad_rate"] >= deciles[i + 1]["bad_rate"] for i in range(9))

    # 4. stability
    s_tr = sc.score_rows(tr)["score"]
    b_tr, b_te = sc.binner.transform_bins(tr[sel]), sc.binner.transform_bins(te[sel])
    young = te[te["age_years"] < 30]
    stability = {
        "score_psi_train_vs_test": psi(s_tr, s_te),
        "csi_train_vs_test": {f: csi(b_tr[f], b_te[f]) for f in sel},
        "illustration_score_psi_train_vs_under_30s": psi(s_tr, sc.score_rows(young)["score"]),
        "illustration_csi_train_vs_under_30s": {f: csi(b_tr[f], sc.binner.transform_bins(young[[f]])[f]) for f in sel},
    }

    # 5. reject inference
    ri = reject_inference(tr, te, sel)

    out = {"feature_checks": feature_checks, "deciles": deciles, "rank_ordering_monotonic": rank_ok,
           "top3_deciles_capture": deciles[2]["cum_bads_captured"], "calibration": calib,
           "stability": stability, "reject_inference": ri}
    (ART / "validation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print("funnel:", funnel)
    print("max |corr| among selected:", feature_checks["max_abs_corr_selected"], "VIF:", feature_checks["vif_selected"])
    print("p-values:", {k: v["p_value"] for k, v in feature_checks["coefficients"].items()})
    print("rank ordering monotonic:", rank_ok, "| top-3 deciles capture", deciles[2]["cum_bads_captured"])
    for d in deciles:
        print(d)
    print("calibration:", calib)
    print("stability:", json.dumps(stability))
    print("reject inference:", json.dumps(ri, indent=1))


if __name__ == "__main__":
    main()
