"""Reproduksi eksperimen di luar server web, berdasarkan Master Notebook K14."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
                             silhouette_score, f1_score, confusion_matrix)
from sklearn.model_selection import (KFold, GroupKFold, train_test_split,
                                     cross_validate, RandomizedSearchCV)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 42
TARGET = "median_house_value"
CAT = "ocean_proximity"
LEVELS = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data():
    frame = pd.read_csv(ROOT / "housing.csv")
    return frame.drop(columns=TARGET), frame[TARGET]


def pipeline(x, estimator, pca=False):
    prep = ColumnTransformer([
        ("angka", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         x.select_dtypes(include="number").columns.tolist()),
        ("kategori", OneHotEncoder(categories=[LEVELS], drop="first",
                                   handle_unknown="ignore", sparse_output=False), [CAT]),
    ])
    steps = [("prep", prep)]
    if pca:
        steps.append(("pca", PCA(n_components=.95, svd_solver="full")))
    return Pipeline(steps + [("reg", estimator)])


def benchmark():
    x, y = data()
    tr, te, a, b = train_test_split(x, y, test_size=.2, random_state=SEED,
                                     stratify=x.total_bedrooms.isna())
    models = {
        "HistGradientBoosting": pipeline(x, HistGradientBoostingRegressor(random_state=SEED)),
        "Random Forest": pipeline(x, RandomForestRegressor(n_estimators=100, max_depth=18,
                                  max_features=.8, random_state=SEED, n_jobs=3)),
        "Ridge": pipeline(x, Ridge(alpha=10)),
        "ElasticNet": pipeline(x, ElasticNet(alpha=.1, l1_ratio=.5, random_state=SEED)),
        "KNN": pipeline(x, KNeighborsRegressor(n_neighbors=9, weights="distance")),
        "SVR": TransformedTargetRegressor(
            regressor=pipeline(x, SVR(C=10, epsilon=.1, cache_size=384)),
            transformer=StandardScaler()),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

    def evaluate(model, splits, groups=None):
        results = cross_validate(model, x, y, cv=splits, groups=groups, scoring=scoring,
                                 error_score="raise", n_jobs=1)
        scores = pd.DataFrame({k: results["test_" + k] * (1 if k == "R2" else -1)
                               for k in scoring})
        if not np.isfinite(scores).all().all():
            raise ValueError("Metrik validasi tidak lengkap.")
        return scores

    results = {}
    for name, model in models.items():
        results[name] = evaluate(model, folds)
        print(name, results[name].mean().round(5).to_dict(), flush=True)
    winner = min(results, key=lambda n: results[n].RMSE.mean())
    groups = np.floor(x.longitude) * 1000 + np.floor(x.latitude)
    results["Spasial"] = evaluate(models[winner], GroupKFold(5), groups)
    demo = clone(models[winner]).fit(tr, a)
    check = float(demo.predict(te.loc[[9695]])[0])
    final = clone(models[winner]).fit(x, y)
    joblib.dump(final, ROOT / "model.joblib", compress=3)
    restored = joblib.load(ROOT / "model.joblib")
    np.testing.assert_allclose(final.predict(te.head()), restored.predict(te.head()))
    print(winner, check, results["Spasial"].mean().to_dict(), flush=True)
    pd.concat(results, names=["model", "fold"]).reset_index().to_csv(ROOT / "folds.csv", index=False)

    def holdout(estimator):
        pred = estimator.predict(te)
        return dict(MAE=mean_absolute_error(b, pred), RMSE=root_mean_squared_error(b, pred),
                    R2=r2_score(b, pred), train=r2_score(a, estimator.predict(tr)))

    rf = RandomForestRegressor(random_state=SEED, n_jobs=3)
    base = pipeline(x, rf)
    search = RandomizedSearchCV(base, {
        "reg__n_estimators": [100, 150, 200], "reg__max_depth": [14, 18, 22, 26],
        "reg__min_samples_split": [2, 5, 10], "reg__min_samples_leaf": [1, 2, 4],
        "reg__max_features": [.6, .8, "sqrt"]}, n_iter=6, cv=3, random_state=SEED,
        scoring="neg_root_mean_squared_error", error_score="raise").fit(tr, a)
    base.fit(tr, a)
    compact = pipeline(x, clone(rf), True).fit(tr, a)
    ratio = PCA(svd_solver="full").fit(base["prep"].transform(tr)).explained_variance_ratio_
    tree = pipeline(x, DecisionTreeRegressor(max_depth=10, random_state=SEED)).fit(tr, a)
    threshold = float(a.median())
    classifier = pipeline(x, GaussianNB()).fit(tr, a > threshold)
    binary = classifier.predict(te)
    geo = tr[["longitude", "latitude"]]
    km = KMeans(n_clusters=6, n_init=10, random_state=SEED).fit(geo)
    summary = dict(
        winner=winner, demo=check, dataset=digest(ROOT / "housing.csv"),
        model=digest(ROOT / "model.joblib"), ratios=ratio.tolist(),
        components=int(compact["pca"].n_components_), params=search.best_params_,
        split={"Random Forest": holdout(base), "Setelah optimasi": holdout(search),
               "Dengan PCA": holdout(compact), "Decision Tree": holdout(tree),
               winner: holdout(demo)},
        threshold=threshold, f1=f1_score(b > threshold, binary),
        matrix=confusion_matrix(b > threshold, binary).tolist(),
        centers=km.cluster_centers_.tolist(),
        silhouette=silhouette_score(geo, km.labels_, sample_size=2000, random_state=SEED))
    (ROOT / "evaluation.json").write_text(json.dumps(summary, indent=2, allow_nan=False,
        default=lambda value: value.item()), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        benchmark()
