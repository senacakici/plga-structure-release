"""Research question 1: how well do recorded properties predict release in studies not used for training?

Every split keeps whole validation groups (studies, with near-duplicate studies merged) together.
All preprocessing and the ridge penalty are fitted on the training part of each split only.
Hyperparameters of the tree models are fixed in advance (no tuning on the test folds).
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SEED = 20261214
RIDGE_ALPHAS = np.logspace(-2, 3, 11)


class GroupedRidge:
    """Ridge whose penalty is chosen by grouped cross-validation inside the training data."""

    def __init__(self, n_inner=5):
        self.n_inner = n_inner

    def get_params(self, deep=False):
        return {"n_inner": self.n_inner}

    def set_params(self, **p):
        self.n_inner = p.get("n_inner", self.n_inner)
        return self

    def fit(self, X, y, groups):
        n_inner = min(self.n_inner, len(np.unique(groups)))
        gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": RIDGE_ALPHAS},
                          cv=GroupKFold(n_splits=n_inner), scoring="neg_mean_squared_error")
        gs.fit(X, y, groups=groups)
        self.model_, self.alpha_ = gs.best_estimator_, gs.best_params_["ridge__alpha"]
        return self

    def predict(self, X):
        return self.model_.predict(X)


def models():
    return {
        "mean": DummyRegressor(strategy="mean"),
        "median": DummyRegressor(strategy="median"),
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": GroupedRidge(),
        "random forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5,
                                               random_state=SEED, n_jobs=2),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
                                random_state=SEED, n_jobs=2, verbosity=0),
    }


def _fit(model, X, y, groups):
    m = model if isinstance(model, GroupedRidge) else clone(model)
    if isinstance(m, GroupedRidge):
        m = GroupedRidge(model.n_inner).fit(X, y, groups)
    else:
        m.fit(X, y)
    return m


def splits(groups, scheme, seed):
    idx = np.arange(len(groups))
    if scheme == "grouped 5-fold":
        return list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx, groups=groups))
    if scheme == "leave one study out":
        return list(LeaveOneGroupOut().split(idx, groups=groups))
    if scheme == "random 5-fold (leaky)":
        return list(KFold(n_splits=5, shuffle=True, random_state=seed).split(idx))
    raise ValueError(scheme)


def oof_predictions(X, y, groups, model, folds):
    """Out-of-fold predictions; asserts that no validation group is on both sides of a split."""
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        pred[te] = _fit(model, X[tr], y[tr], groups[tr]).predict(X[te])
    return pred


def check_grouping(groups, folds):
    for tr, te in folds:
        if set(groups[tr]) & set(groups[te]):
            raise AssertionError("a validation group appears in both training and test data")


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))), "R2": r2_score(y, p)}


def evaluate(X, y, groups, model_set, scheme="grouped 5-fold", repeats=10, keep_oof=False):
    """Metrics on pooled out-of-fold predictions, one row per (model, repeat)."""
    rows, oof = [], {}
    for r in range(repeats):
        folds = splits(groups, scheme, SEED + r)
        if scheme != "random 5-fold (leaky)":
            check_grouping(groups, folds)
        for name, model in model_set.items():
            p = oof_predictions(X, y, groups, model, folds)
            rows.append({"model": name, "repeat": r, **metrics(y, p)})
            if keep_oof:
                oof[(name, r)] = p
    return pd.DataFrame(rows), oof


def summarise(res):
    g = res.groupby("model")[["MAE", "RMSE", "R2"]]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    return out[["MAE_mean", "MAE_sd", "RMSE_mean", "RMSE_sd", "R2_mean", "R2_sd"]]


def permutation_importance_grouped(X, y, groups, model, columns, blocks, repeats=5, n_perm=20, seed=SEED):
    """Increase in held-out MAE when a feature (or block of one-hot columns) is shuffled within the test fold."""
    rng = np.random.default_rng(seed)
    units = {}
    for c in columns:
        b = next((k for k, v in blocks.items() if c in v), None)
        units.setdefault(b or c, []).append(columns.index(c))
    rows = []
    for r in range(repeats):
        for tr, te in splits(groups, "grouped 5-fold", seed + r):
            m = _fit(model, X[tr], y[tr], groups[tr])
            base = mean_absolute_error(y[te], m.predict(X[te]))
            for unit, cols in units.items():
                # all n_perm shuffled copies of the test fold are predicted in one call (same result, much faster)
                stack = []
                for _ in range(n_perm):
                    Xp = X[te].copy()
                    perm = rng.permutation(len(te))
                    Xp[:, cols] = Xp[perm][:, cols]
                    stack.append(Xp)
                pred = m.predict(np.vstack(stack)).reshape(n_perm, len(te))
                inc = [mean_absolute_error(y[te], p) - base for p in pred]
                rows.append({"feature": unit, "repeat": r, "MAE_increase": float(np.mean(inc))})
    df = pd.DataFrame(rows)
    per_repeat = df.groupby(["feature", "repeat"])["MAE_increase"].mean().reset_index()
    return per_repeat.groupby("feature")["MAE_increase"].agg(["mean", "std"]).sort_values("mean", ascending=False)


def null_distribution(X, y, groups, model, n_perm=100, seed=SEED):
    """R2 of grouped 5-fold CV after shuffling the target across formulations (one fold assignment)."""
    rng = np.random.default_rng(seed)
    folds = splits(groups, "grouped 5-fold", seed)
    out = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        out.append(r2_score(yp, oof_predictions(X, yp, groups, model, folds)))
    return np.array(out)


def synthetic_controls(X, groups, seed=SEED):
    """Two targets with known structure, to check what the validation can and cannot recover.

    linear: 0.6*z1 - 0.4*z2 + 0.3*z3 + noise (signal in the features, R2 ceiling ~0.6)
    study-only: a random offset per validation group + noise (no signal in the features)
    """
    rng = np.random.default_rng(seed)
    Z = (X - X.mean(0)) / X.std(0)
    signal = 0.6 * Z[:, 0] - 0.4 * Z[:, 3] + 0.3 * Z[:, 6]
    y_lin = signal + rng.normal(0, np.std(signal) * np.sqrt(1 / 0.6 - 1), len(signal))
    off = {g: rng.normal() for g in np.unique(groups)}
    y_study = np.array([off[g] for g in groups]) + rng.normal(0, 0.5, len(groups))
    return {"synthetic linear signal": y_lin, "synthetic study offset only": y_study}


def error_by_condition(oof: pd.DataFrame, form: pd.DataFrame, X: pd.DataFrame, groups: pd.Series, repeat_seed=SEED):
    """Held-out absolute error by (a) whether the drug occurs in the training studies, (b) distance to training data.

    Uses the fold assignment of repeat 0 (the one stored in the out-of-fold file). Distance is the
    Euclidean distance, in standardised feature space, to the nearest training formulation.
    """
    rows = []
    for t, o in oof.groupby("target"):
        idx = o["fid"].drop_duplicates().to_numpy()
        g = groups.loc[idx].to_numpy()
        folds = splits(g, "grouped 5-fold", repeat_seed)
        drug = form.loc[idx, "drug"].str.lower().to_numpy()
        Xi = X.loc[idx].to_numpy(float)
        seen, dist = np.zeros(len(idx), bool), np.zeros(len(idx))
        for tr, te in folds:
            mu, sd = Xi[tr].mean(0), Xi[tr].std(0)
            sd[sd == 0] = 1
            Ztr, Zte = (Xi[tr] - mu) / sd, (Xi[te] - mu) / sd
            dist[te] = np.sqrt(((Zte[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1)).min(1)
            seen[te] = np.isin(drug[te], drug[tr])
        cond = pd.DataFrame({"fid": idx, "drug_seen_in_training": seen, "nn_distance": dist})
        cond["distance_tercile"] = pd.qcut(cond["nn_distance"], 3, labels=["near", "middle", "far"])
        for m, om in o.groupby("model"):
            d = om.merge(cond, on="fid")
            d["abs_err"] = (d["observed"] - d["predicted"]).abs()
            for col in ["drug_seen_in_training", "distance_tercile"]:
                for lev, dd in d.groupby(col, observed=True):
                    rows.append({"target": t, "model": m, "condition": col, "level": str(lev), "n": len(dd),
                                 "MAE": dd["abs_err"].mean(),
                                 "R2": r2_score(dd["observed"], dd["predicted"]) if len(dd) > 2 else np.nan})
    return pd.DataFrame(rows)


def null_summary(null_df, all_repeats, feature_set="design+char+drug"):
    """Observed R² of the first fold assignment (the one the null uses) against the shuffled-target null."""
    rows = []
    for (t, m), g in null_df.groupby(["target", "model"], sort=False):
        obs = all_repeats[(all_repeats["target"] == t) & (all_repeats["feature_set"] == feature_set)
                          & (all_repeats["model"] == m) & (all_repeats["repeat"] == 0)]["R2"].iloc[0]
        v = g["R2_shuffled"].to_numpy()
        rows.append(dict(target=t, model=m, observed_R2_repeat0=obs, null_mean=v.mean(),
                         null_95th=np.percentile(v, 95), null_max=v.max(),
                         p=(1 + (v >= obs).sum()) / (1 + len(v)), n_perm=len(v)))
    return pd.DataFrame(rows)
