### CLAUDE CODE WROTE ALL OF THIS CODE

"""Model code for the dashboard.

Each function reproduces the final model from one of the project
notebooks, using the same data, features, settings and random seeds,
and returns plain results (numbers and tables) for app.py to plot.

- run_linear():     03_Lasso_Regularization/Sleep_LR_V1_lasso.ipynb
- run_logistic():   03_Lasso_Regularization/Lasso_Sleep_MNR_V2.ipynb and
                    03_Lasso_Regularization/Lasso_MVR_Binned_Sleep_Hours_v1.ipynb
- run_knn():        04_KNN_and_Hierarchical_Clustering/knn_no_sleep_vars.ipynb
- run_clustering(): 04_KNN_and_Hierarchical_Clustering/hierarchical_clustering_no_sleep_vars.ipynb

Every model leaves out all of the sleep variables except the one it
predicts, so no model is built from other measures of sleep.
- run_cluster_bootstrap(): bootstrap comparison of the two clusters
  (dashboard-only extra analysis, no notebook)
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, lasso_path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICALS = [
    "gender",
    "occupation_status",
    "country_region",
    "primary_device_used_at_night",
    "bedtime_routine_type",
]

# Sleep outcomes left out of both models' inputs
OUTCOMES = ["sleep_quality_category", "sleep_quality_score", "weekly_sleep_debt_hours"]

# Binned sleep quality score (same bins as the KNN and logistic models),
# used to describe the clusters. sleep_quality_category is not used.
QUALITY_ORDER = ["Poor (2-3)", "Good (4)", "Best (5)"]


def bin_quality_score(score):
    """Poor = 2 or 3, Good = 4, Best = 5."""
    return score.map({2: "Poor (2-3)", 3: "Poor (2-3)", 4: "Good (4)", 5: "Best (5)"})

# Sleep variables. Every model leaves these out of its predictors (except
# the one it predicts), as the notebooks do. KNN and clustering leave out
# all of them.
CLUSTER_SLEEP_OUTCOMES = [
    "sleep_hours_per_night",
    "sleep_latency_minutes",
    "number_of_night_wakeups",
    "daytime_fatigue_score",
    "sleep_quality_score",
    "weekly_sleep_debt_hours",
]


def drop_other_sleep_vars(sleep, target):
    """Keep the target; drop every other sleep variable (and the unused
    sleep_quality_category)."""
    others = [c for c in CLUSTER_SLEEP_OUTCOMES if c != target]
    return sleep.drop(columns=others + ["sleep_quality_category"])

# Parallel workers for the grid searches. Kept small because each worker
# is a separate Python process with its own memory, and the hosted app
# (Streamlit Community Cloud) has a tight memory limit. Results are the
# same for any value; only the speed changes.
N_JOBS = 2

BINARIES = [
    "uses_night_mode",
    "keeps_phone_in_bedroom",
    "consumes_negative_news_content",
    "uses_sleep_tracking_app",
    "doomscroller",
]


def pretty_feature(name):
    """Turn a pipeline feature name into a readable label.

    'num__bedtime_screen_time_minutes' -> 'Bedtime Screen Time Minutes'
    'cat__country_region_India'        -> 'Country Region: India'
    """
    name = name.split("__", 1)[-1]
    for cat in CATEGORICALS:
        if name.startswith(cat + "_"):
            level = name[len(cat) + 1:]
            return f"{cat.replace('_', ' ').title()}: {level}"
    return name.replace("_", " ").title()


# ==================================================
# LINEAR REGRESSION (NO REGULARIZATION AND LASSO)
# ==================================================

def _regression_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def run_linear(sleep):
    """Predict sleep_hours_per_night with plain and Lasso linear regression."""
    data = drop_other_sleep_vars(sleep, "sleep_hours_per_night")

    y = data["sleep_hours_per_night"]
    X = data.drop(columns="sleep_hours_per_night")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=12)

    numerics = [c for c in X.columns if c not in CATEGORICALS + BINARIES]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numerics),
        ("bin", "passthrough", BINARIES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="warn",
                              sparse_output=False), CATEGORICALS),
    ])

    results = {"n_train": len(X_train), "n_test": len(X_test)}

    for key, regressor in [("ols", LinearRegression()),
                           ("lasso", LassoCV(cv=5, random_state=12))]:
        model = Pipeline([("transformers", clone(preprocessor)),
                          ("regressor", regressor)])
        model.fit(X_train, y_train)

        y_test_pred = model.predict(X_test)
        names = model["transformers"].get_feature_names_out()

        results[key] = {
            "train": _regression_metrics(y_train, model.predict(X_train)),
            "test": _regression_metrics(y_test, y_test_pred),
            "predictions": pd.DataFrame({"actual": y_test.to_numpy(),
                                         "predicted": y_test_pred}),
            "coefs": pd.DataFrame({
                "feature": [pretty_feature(n) for n in names],
                "coef": model["regressor"].coef_,
            }),
            "n_features": len(names),
        }

        if key == "lasso":
            lasso = model["regressor"]
            results[key]["alpha"] = lasso.alpha_
            results[key]["n_kept"] = int(np.sum(lasso.coef_ != 0))
            results[key]["cv_curve"] = pd.DataFrame({
                "alpha": lasso.alphas_,
                "mse_mean": lasso.mse_path_.mean(axis=1),
                "mse_std": lasso.mse_path_.std(axis=1),
            })

            # Coefficient paths: how each coefficient shrinks as alpha grows
            Xt = model["transformers"].transform(X_train)
            Xt_c = Xt - Xt.mean(axis=0)
            y_c = y_train - y_train.mean()
            alphas, paths, _ = lasso_path(Xt_c, y_c, alphas=lasso.alphas_)
            results[key]["paths"] = pd.DataFrame(
                paths.T, columns=[pretty_feature(n) for n in names]
            ).assign(alpha=alphas)

    return results


# ==================================================
# KNN
# ==================================================

def _knn_search(X_train, y_train, numerics, categoricals):
    """Grid-search k and weighting with 5-fold CV, as in the notebook."""
    transformers = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numerics),
    ]
    if categoricals:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categoricals))

    pipe = Pipeline([("prep", ColumnTransformer(transformers)),
                     ("knn", KNeighborsClassifier())])

    param_grid = {"knn__n_neighbors": list(range(1, 152, 2)),
                  "knn__weights": ["uniform", "distance"]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=6021)

    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=N_JOBS)
    grid.fit(X_train, y_train)
    return grid


KNN_ORDER = ["Poor", "Good", "Best"]


def run_knn(sleep):
    """Predict binned sleep quality score (Poor 2-3 / Good 4 / Best 5) with KNN.

    Same bins as the Lasso logistic model (Lasso_Sleep_MNR_V2.ipynb). Follows
    knn_no_sleep_vars.ipynb: every sleep outcome is left out of the
    predictors, so the model predicts sleep quality from behavior and
    demographics only.
    """
    y = sleep["sleep_quality_score"].map({2: "Poor", 3: "Poor", 4: "Good", 5: "Best"})
    X = sleep.drop(columns=CLUSTER_SLEEP_OUTCOMES + ["sleep_quality_category"])
    numerics = [c for c in X.columns if c not in CATEGORICALS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=12)

    grid = _knn_search(X_train, y_train, numerics, CATEGORICALS)
    y_pred = grid.predict(X_test)

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    cv_curve = (
        pd.DataFrame(grid.cv_results_)
        [["param_knn__n_neighbors", "param_knn__weights", "mean_test_score"]]
        .rename(columns={"param_knn__n_neighbors": "k",
                         "param_knn__weights": "weights",
                         "mean_test_score": "cv_accuracy"})
    )
    cv_curve["k"] = cv_curve["k"].astype(int)

    recall = pd.Series(
        recall_score(y_test, y_pred, labels=KNN_ORDER, average=None, zero_division=0),
        index=KNN_ORDER,
    )

    # Same search without the text categoricals
    grid_num = _knn_search(X_train, y_train, numerics, [])

    return {
        "best_k": grid.best_params_["knn__n_neighbors"],
        "best_weights": grid.best_params_["knn__weights"],
        "cv_accuracy": grid.best_score_,
        "test_accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "baseline_accuracy": baseline.score(X_test, y_test),
        "class_counts": y.value_counts().reindex(KNN_ORDER),
        "numeric_only_test_accuracy": grid_num.score(X_test, y_test),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "cv_curve": cv_curve,
        "confusion": pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=KNN_ORDER),
            index=KNN_ORDER, columns=KNN_ORDER,
        ),
        "recall": recall,
    }


# ==================================================
# HIERARCHICAL CLUSTERING
# ==================================================

def run_clustering(sleep):
    """Gower distance + complete linkage on behavior and demographics only,
    cut into 2 clusters."""
    data = sleep.drop(columns=CLUSTER_SLEEP_OUTCOMES + ["sleep_quality_category"]).copy()
    for c in ["caffeine_intake_mg_per_day", "exercise_minutes_per_day"]:
        data[c] = data[c].fillna(data[c].median())

    numerics = [c for c in data.columns if c not in CATEGORICALS]

    # Gower distance: range-scaled Manhattan for numbers,
    # mismatch count for categories, averaged over all variables
    numbers = data[numerics]
    numbers_scaled = (numbers - numbers.min()) / (numbers.max() - numbers.min()).replace(0, 1)
    d_num = pdist(numbers_scaled.to_numpy(), metric="cityblock")

    codes = data[CATEGORICALS].apply(lambda x: x.astype("category").cat.codes).to_numpy()
    d_cat = pdist(codes, metric="hamming") * len(CATEGORICALS)

    D = (d_num + d_cat) / (len(numerics) + len(CATEGORICALS))
    D_square = squareform(D)

    Z = linkage(D, method="complete")

    # Silhouette for K = 2..10
    silhouettes = []
    for k in range(2, 11):
        groups_k = cut_tree(Z, n_clusters=[k]).ravel()
        silhouettes.append({"K": k,
                            "silhouette": silhouette_score(D_square, groups_k, metric="precomputed")})
    silhouettes = pd.DataFrame(silhouettes)

    clusters = fcluster(Z, t=2, criterion="maxclust")

    # Label the group with more bedtime screen time as Cluster 2,
    # as in the notebook
    heavy = data.groupby(clusters)["bedtime_screen_time_minutes"].mean().idxmax()
    clusters = np.where(clusters == heavy, 2, 1)
    data["cluster"] = clusters

    # How far apart the clusters are on each variable,
    # in standard deviations (cluster 2 minus cluster 1)
    profile = data.groupby("cluster")[numerics].mean().T
    profile["std_diff"] = (profile[2] - profile[1]) / data[numerics].std()
    profile = profile.reindex(profile["std_diff"].abs().sort_values(ascending=False).index)

    # Truncated dendrogram coordinates (top 30 branches) for plotting
    dendro = dendrogram(Z, truncate_mode="lastp", p=30, no_plot=True)

    outcomes = sleep[CLUSTER_SLEEP_OUTCOMES].copy()
    outcomes["cluster"] = clusters
    quality_by_cluster = (
        pd.crosstab(outcomes["cluster"], bin_quality_score(outcomes["sleep_quality_score"]),
                    normalize="index")
        [QUALITY_ORDER]
    )

    return {
        "data": data,
        "numerics": numerics,
        "sizes": pd.Series(clusters).value_counts().sort_index(),
        "silhouette": silhouette_score(D_square, clusters, metric="precomputed"),
        "silhouettes": silhouettes,
        "profile": profile,
        "dendro_icoord": dendro["icoord"],
        "dendro_dcoord": dendro["dcoord"],
        "quality_by_cluster": quality_by_cluster,
        "outcome_means": outcomes.groupby("cluster")[CLUSTER_SLEEP_OUTCOMES].mean(),
    }


# ==================================================
# BOOTSTRAP COMPARISON OF THE TWO CLUSTERS
# ==================================================

def run_cluster_bootstrap(clustering, sleep, n_boot=5000, seed=6021):
    """Bootstrap the difference in means (Cluster 2 minus Cluster 1).

    Each resample draws people with replacement within each cluster,
    so the cluster sizes stay fixed. Every variable is compared on
    the same resampled people.

    Returns a summary table (one row per variable) and the bootstrap
    differences, so the app can pick the confidence level.
    """
    data = clustering["data"]

    # Variables used to build the clusters
    compare = data[clustering["numerics"]].copy()
    group = {c: "Clustering input" for c in compare.columns}

    # Sleep outcomes that were left out of the clustering
    for c in CLUSTER_SLEEP_OUTCOMES:
        compare[c] = sleep[c]
    compare["poor_sleep"] = sleep["sleep_quality_score"].isin([2, 3]).astype(float)
    compare["best_sleep"] = (sleep["sleep_quality_score"] == 5).astype(float)
    for c in CLUSTER_SLEEP_OUTCOMES + ["poor_sleep", "best_sleep"]:
        group[c] = "Sleep outcome (not used in clustering)"

    values = compare.to_numpy(dtype=float)
    in_1 = (data["cluster"] == 1).to_numpy()
    in_2 = (data["cluster"] == 2).to_numpy()
    v1, v2 = values[in_1], values[in_2]

    rng = np.random.default_rng(seed)
    idx1 = rng.integers(0, len(v1), size=(n_boot, len(v1)))
    idx2 = rng.integers(0, len(v2), size=(n_boot, len(v2)))

    boot = np.empty((n_boot, values.shape[1]))
    for j in range(values.shape[1]):
        boot[:, j] = v2[idx2, j].mean(axis=1) - v1[idx1, j].mean(axis=1)

    diff = v2.mean(axis=0) - v1.mean(axis=0)

    # Two-sided bootstrap p-value: how often the resampled
    # difference lands on the other side of zero
    p = 2 * np.minimum((boot <= 0).mean(axis=0), (boot >= 0).mean(axis=0))

    labels = {
        "poor_sleep": "Share With Poor Sleep (Score 2-3)",
        "best_sleep": "Share With Best Sleep (Score 5)",
        "doomscroller": "Share Who Doomscroll",
    }

    summary = pd.DataFrame({
        "variable": compare.columns,
        "label": [labels.get(c, c.replace("_", " ").title()) for c in compare.columns],
        "group": [group[c] for c in compare.columns],
        "mean_1": v1.mean(axis=0),
        "mean_2": v2.mean(axis=0),
        "diff": diff,
        "sd": values.std(axis=0, ddof=1),
        "p_value": np.minimum(p, 1.0),
    })

    return {
        "summary": summary,
        "boot": pd.DataFrame(boot, columns=compare.columns),
        "n_boot": n_boot,
        "sizes": clustering["sizes"],
    }


# ==================================================
# LOGISTIC REGRESSION (BINNED SLEEP QUALITY AND HOURS)
# ==================================================

QUALITY_BINS = {0: "Poor (2-3)", 1: "Good (4)", 2: "Best (5)"}

HOURS_BINS = {
    "(0.0, 6.5]": "Under 6.5 hrs",
    "(6.5, 7.0]": "6.5-7 hrs",
    "(7.0, 7.5]": "7-7.5 hrs",
    "(7.5, 8.0]": "7.5-8 hrs",
    "(8.0, 8.5]": "8-8.5 hrs",
    "(8.5, 24.0]": "Over 8.5 hrs",
}


def _logistic_preprocessor(X):
    numerics = [c for c in X.columns if c not in CATEGORICALS + BINARIES]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numerics),
        ("bin", "passthrough", BINARIES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="warn"), CATEGORICALS),
    ])


def _classification_metrics(y_true, proba, pred, classes):
    return {
        "log_loss": log_loss(y_true, proba, labels=classes),
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
    }


def _unregularized_candidates(prep):
    """OvR and multinomial logistic regression with sklearn's defaults."""
    return {
        "OvR": Pipeline([("transformers", clone(prep)),
                         ("model", OneVsRestClassifier(LogisticRegression(
                             max_iter=5000, random_state=123)))]),
        "Multinomial": Pipeline([("transformers", clone(prep)),
                                 ("model", LogisticRegression(
                                     max_iter=5000, random_state=123))]),
    }


def _logistic_version(candidates, splits, class_names, select_by, final_on):
    """Fit OvR and multinomial candidates, pick one, and summarize it.

    candidates: {"OvR": estimator, "Multinomial": estimator}
    select_by:  "val" (lowest validation log loss) or "cv" (best CV score)
    final_on:   "train" (refit the winner on all training data, as in
                the sleep quality notebook) or "fit" (keep the winner as
                fit on the smaller fitting set, as in the sleep hours
                notebook)
    """
    X_fit, y_fit, X_val, y_val, X_train, y_train, X_test, y_test = splits

    baseline = DummyClassifier(strategy="prior").fit(X_fit, y_fit)
    classes = baseline.classes_

    comparison = [{
        "model": "Baseline",
        **_classification_metrics(y_val, baseline.predict_proba(X_val),
                                  baseline.predict(X_val), classes),
    }]
    fitted = {}
    for name, est in candidates.items():
        est.fit(X_fit, y_fit)
        fitted[name] = est
        comparison.append({
            "model": name,
            **_classification_metrics(y_val, est.predict_proba(X_val),
                                      est.predict(X_val), classes),
        })
    comparison = pd.DataFrame(comparison)

    if select_by == "cv":
        chosen = max(fitted, key=lambda k: fitted[k].best_score_)
    else:
        model_rows = comparison[comparison["model"] != "Baseline"]
        chosen = model_rows.loc[model_rows["log_loss"].idxmin(), "model"]

    if final_on == "train":
        final = clone(fitted[chosen]).fit(X_train, y_train)
    else:
        final = fitted[chosen]

    result = {"chosen": chosen, "comparison": comparison, "select_by": select_by}

    if isinstance(final, GridSearchCV):
        param = list(final.best_params_)[0]
        result["C"] = float(final.best_params_[param])
        cv_res = pd.DataFrame(final.cv_results_)
        result["cv_curve"] = pd.DataFrame({
            "C": cv_res[f"param_{param}"].astype(float),
            "log_loss": -cv_res["mean_test_score"],
            "std": cv_res["std_test_score"],
        })
        pipe = final.best_estimator_
    else:
        pipe = final

    proba = pipe.predict_proba(X_test)
    pred = pipe.predict(X_test)
    result["test"] = _classification_metrics(y_test, proba, pred, classes)

    test_baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    result["baseline_test"] = _classification_metrics(
        y_test, test_baseline.predict_proba(X_test),
        test_baseline.predict(X_test), classes)

    labels = [class_names[c] for c in classes]
    result["confusion"] = pd.DataFrame(
        confusion_matrix(y_test, pred, labels=classes), index=labels, columns=labels)
    result["recall"] = pd.Series(
        recall_score(y_test, pred, labels=classes, average=None, zero_division=0),
        index=labels)

    model = pipe[-1]
    if hasattr(model, "estimators_"):   # one-vs-rest: one binary model per class
        coef = np.vstack([e.coef_[0] for e in model.estimators_])
    else:
        coef = model.coef_
    names = [pretty_feature(n) for n in pipe[0].get_feature_names_out()]
    result["coefs"] = pd.DataFrame(coef.T, index=names, columns=labels)
    result["n_features"] = len(names)
    result["n_used"] = int((result["coefs"] != 0).any(axis=1).sum())
    return result


def _split_four_ways(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=12)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=12)
    return (X_fit, y_fit, X_val, y_val, X_train, y_train, X_test, y_test)


def run_logistic(sleep):
    """Binned sleep quality and binned sleep hours, each with and without Lasso."""
    results = {}

    # ---------- Sleep quality: Poor (2-3) / Good (4) / Best (5) ----------
    # 03_Lasso_Regularization/Lasso_Sleep_MNR_V2.ipynb (both versions)
    data = drop_other_sleep_vars(sleep, "sleep_quality_score")
    y = data["sleep_quality_score"].map({2: 0, 3: 0, 4: 1, 5: 2})
    X = data.drop(columns="sleep_quality_score")
    splits = _split_four_ways(X, y)
    prep = _logistic_preprocessor(X)

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=12)
    c_grid = np.logspace(-3, 2, 30)
    lasso = {
        "OvR": GridSearchCV(
            Pipeline([("transformers", clone(prep)),
                      ("model", OneVsRestClassifier(LogisticRegression(
                          penalty="l1", solver="liblinear", max_iter=5000,
                          random_state=123)))]),
            {"model__estimator__C": c_grid}, cv=cv5, scoring="neg_log_loss", n_jobs=N_JOBS),
        "Multinomial": GridSearchCV(
            Pipeline([("transformers", clone(prep)),
                      ("model", LogisticRegression(
                          penalty="l1", solver="saga", max_iter=10000,
                          random_state=123))]),
            {"model__C": c_grid}, cv=cv5, scoring="neg_log_loss", n_jobs=N_JOBS),
    }

    results["quality"] = {
        "class_counts": y.map(QUALITY_BINS).value_counts().reindex(list(QUALITY_BINS.values())),
        "unreg": _logistic_version(_unregularized_candidates(prep), splits,
                                   QUALITY_BINS, "val", "train"),
        "lasso": _logistic_version(lasso, splits, QUALITY_BINS, "val", "train"),
    }

    # ---------- Sleep hours: 6 bins ----------
    # 03_Lasso_Regularization/Lasso_MVR_Binned_Sleep_Hours_v1.ipynb (Lasso).
    # The unregularized version is dashboard-only: the same setup without
    # the L1 penalty, chosen and refit like the sleep quality models.
    data = drop_other_sleep_vars(sleep, "sleep_hours_per_night")
    y = pd.cut(data["sleep_hours_per_night"],
               bins=[0, 6.5, 7, 7.5, 8, 8.5, 24]).astype("string")
    X = data.drop(columns="sleep_hours_per_night")
    splits = _split_four_ways(X, y)
    prep = _logistic_preprocessor(X)

    c_values = [0.02, 0.05, 0.1, 0.15, 0.2, 0.5, 1]
    c_grid = np.unique(np.r_[np.logspace(-4, 3, 36), c_values])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=6021)
    lasso = {
        "OvR": GridSearchCV(
            Pipeline([("transformers", clone(prep)),
                      ("model", OneVsRestClassifier(LogisticRegression(
                          C=0.15, solver="saga", penalty="l1", max_iter=5000,
                          random_state=123)))]),
            {"model__estimator__C": c_grid}, cv=cv, scoring="neg_log_loss", n_jobs=N_JOBS),
        "Multinomial": GridSearchCV(
            Pipeline([("transformers", clone(prep)),
                      ("model", LogisticRegression(
                          C=0.1, solver="saga", penalty="l1", max_iter=5000,
                          random_state=123))]),
            {"model__C": c_grid}, cv=cv, scoring="neg_log_loss", n_jobs=N_JOBS),
    }

    results["hours"] = {
        "class_counts": y.map(HOURS_BINS).value_counts().reindex(list(HOURS_BINS.values())),
        "unreg": _logistic_version(_unregularized_candidates(prep), splits,
                                   HOURS_BINS, "val", "train"),
        # The notebook picks OvR vs. multinomial by validation log loss
        # and keeps the winner as fit on the fitting set
        "lasso": _logistic_version(lasso, splits, HOURS_BINS, "val", "fit"),
    }

    return results
