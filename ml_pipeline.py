"""Data Sentinel: machine-learning logic only (no Streamlit). Import it from any script or notebook.

Pipeline: coerce -> prepare (clean + split + encode) -> feature_scores/select_features -> train_and_compare -> evaluate.
"""
import io
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_curve, auc)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def sample_df():
    r = np.random.default_rng(7)
    n = 500
    plan = r.choice(["Basic", "Basic", "Pro", "Premium"], n)
    ten, calls = r.integers(0, 61, n), (r.random(n) * r.random(n) * 10).astype(int)
    inc = (25000 + r.random(n) * 70000 + (plan == "Premium") * 20000).round()
    z = -.05 * ten + .45 * calls + np.where(plan == "Basic", .9, np.where(plan == "Pro", 0, -.8)) - .5 + (r.random(n) - .5) * 1.5
    df = pd.DataFrame({"customer_id": 1000 + np.arange(n), "age": r.integers(20, 66, n).astype(float), "income": inc,
                       "tenure_months": ten, "plan": plan, "region": r.choice(["North", "South", "East", "West"], n),
                       "support_calls": calls, "churn": np.where(z > 0, "Yes", "No")})
    df.loc[::13, "age"] = np.nan
    df.loc[::17, "income"] = np.nan
    df.loc[::53, "income"] *= 8
    return pd.concat([df, df.iloc[:6]], ignore_index=True)


def coerce(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("string"):
            df[c] = df[c].replace(r"^\s*(?i:na|n/a|nan|null|none|\?|-)?\s*$", np.nan, regex=True)
            n = pd.to_numeric(df[c], errors="coerce")
            if df[c].notna().sum() and n.notna().sum() / df[c].notna().sum() >= .9:
                df[c] = n
    return df


def prepare(df, target, task, o, test_size):
    log = []
    d = df.dropna(subset=[target])
    log.append(f"Removed {len(df) - len(d)} rows with a missing target")
    if o["dedupe"]:
        n = len(d); d = d.drop_duplicates(); log.append(f"Removed {n - len(d)} duplicate rows")
    if o["drop_rows"]:
        n = len(d); d = d.dropna(); log.append(f"Dropped {n - len(d)} rows containing missing values")
    if len(d) > 20000:
        d = d.sample(20000, random_state=42); log.append("Sampled 20,000 rows for speed")
    X, y = d.drop(columns=[target]), d[target]
    drop = []
    for c in X.columns:
        nn, nu, isnum = X[c].notna().sum(), X[c].nunique(), pd.api.types.is_numeric_dtype(X[c])
        if X[c].isna().mean() * 100 > o["drop_pct"]: why = "too many missing values"
        elif nu <= 1: why = "constant"
        elif not isnum and (nu > .9 * nn or nu > 50): why = "ID-like / too many categories"
        elif isnum and nu == nn and c.lower().replace(" ", "_").endswith(("id", "index")): why = "ID-like"
        else: continue
        drop.append(c); log.append(f'Dropped "{c}" ({why})')
    X = X.drop(columns=drop)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns left. Relax the cleaning options.")
    cls = task == "Classification"
    if cls:
        le = LabelEncoder(); y = pd.Series(le.fit_transform(y.astype(str)), index=y.index); classes = list(le.classes_)
    else:
        y = pd.to_numeric(y, errors="coerce"); keep = y.notna(); X, y = X[keep], y[keep]; classes = None
    num = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X if c not in num]
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    strat = y if cls and y.value_counts().min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)
    Xtr, Xte = Xtr.copy(), Xte.copy()
    if num and o["outliers"] != "none":
        q1, q3 = Xtr[num].quantile(.25), Xtr[num].quantile(.75)
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        if o["outliers"] == "clip":
            Xtr[num], Xte[num] = Xtr[num].clip(lo, hi, axis=1), Xte[num].clip(lo, hi, axis=1)
            log.append("Outliers clipped to IQR bounds (learned on training rows)")
        else:
            ok = (((Xtr[num] >= lo) & (Xtr[num] <= hi)) | Xtr[num].isna()).all(axis=1)
            log.append(f"Removed {(~ok).sum()} outlier rows from training data"); Xtr, ytr = Xtr[ok], ytr[ok]
    nimp = {"median": dict(strategy="median"), "mean": dict(strategy="mean"), "zero": dict(strategy="constant", fill_value=0)}[o["num_imp"]]
    cimp = dict(strategy="constant", fill_value="Unknown") if o["cat_imp"] == "Unknown" else dict(strategy="most_frequent")
    pre = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(**nimp)), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("fill", SimpleImputer(**cimp)), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
    Xtr_p, Xte_p = pre.fit_transform(Xtr), pre.transform(Xte)
    log.append("Imputed, standardised numbers and one-hot encoded categories (fitted on training rows only)")
    return dict(Xtr=Xtr, Xte=Xte, ytr=ytr.to_numpy(), yte=yte.to_numpy(), Xtr_p=Xtr_p, Xte_p=Xte_p, pre=pre,
                names=list(pre.get_feature_names_out()), num=num, cat=cat, classes=classes, log=log, dropped=drop)


def select_features(scores, X, k, red):
    ch = []
    with np.errstate(all="ignore"):
        for i in np.argsort(-scores):
            if len(ch) >= k: break
            if red and any(abs(np.corrcoef(X[:, i], X[:, j])[0, 1]) > .95 for j in ch): continue
            ch.append(int(i))
    return sorted(ch)


def make(name, cls, hp):
    pick = lambda a, b: a if cls else b
    return {"Linear / Logistic": pick(LogisticRegression(max_iter=1000), LinearRegression()),
            "KNN": pick(KNeighborsClassifier, KNeighborsRegressor)(n_neighbors=hp["k"]),
            "Decision Tree": pick(DecisionTreeClassifier, DecisionTreeRegressor)(max_depth=hp["depth"], random_state=42),
            "Random Forest": pick(RandomForestClassifier, RandomForestRegressor)(n_estimators=hp["trees"], random_state=42, n_jobs=-1),
            "Gradient Boosting": pick(GradientBoostingClassifier, GradientBoostingRegressor)(random_state=42)}[name]


def metrics(m, X, y, cls):
    p = m.predict(X)
    if cls:
        return dict(main=accuracy_score(y, p), f1=f1_score(y, p, average="macro"))
    return dict(main=r2_score(y, p), rmse=float(np.sqrt(mean_squared_error(y, p))), mae=mean_absolute_error(y, p))


def source_cols(names, sel, num, cat):
    out = []
    for i in sel:
        n = names[i]
        c = n[5:] if n.startswith("num__") else next(c for c in sorted(cat, key=len, reverse=True) if n[5:].startswith(c + "_"))
        if c not in out: out.append(c)
    return [c for c in num + cat if c in out]


def guess_task(series):
    """Numeric target with many distinct values -> regression, otherwise classification."""
    return "Regression" if pd.api.types.is_numeric_dtype(series) and series.nunique() > 10 else "Classification"


def feature_scores(X, y, cls):
    """ANOVA F-score (classification) or regression F-score of every encoded feature."""
    fn = f_classif if cls else f_regression
    with np.errstate(all="ignore"):
        return np.nan_to_num(fn(X, y)[0])


def default_k(scores, n):
    return min(n, max(2, int((scores > 1).sum())))


def train_and_compare(Xa, ytr, Xb, yte, cls, chosen, hp, folds, final, progress=None):
    """Cross-validate every chosen model on training rows, fit it, score it on the test rows."""
    scoring = "accuracy" if cls else "r2"
    f = min(folds, int(np.bincount(ytr).min())) if cls and np.bincount(ytr).min() >= 2 else folds
    rows, models = [], {}
    for i, n in enumerate(chosen):
        m, t0 = make(n, cls, hp), time.time()
        cv = cross_val_score(m, Xa, ytr, cv=f, scoring=scoring)
        m.fit(Xa, ytr)
        fit = time.time() - t0
        s = metrics(m, Xb, yte, cls)
        rows.append({"Model": n, "CV mean": cv.mean(), "CV std": cv.std(), "Test " + ("accuracy" if cls else "R²"): s["main"],
                     **({"Test macro F1": s["f1"]} if cls else {"Test RMSE": s["rmse"], "Test MAE": s["mae"]}), "Time (s)": fit})
        models[n] = m
        if progress: progress((i + 1) / len(chosen))
    tbl = pd.DataFrame(rows)
    best = tbl.loc[tbl["CV mean"].idxmax(), "Model"] if final.startswith("Auto") else final
    return tbl, models, best


def baseline(Xa, ytr, Xb, yte, cls):
    """Naive reference: majority-class accuracy, or RMSE of always predicting the training mean."""
    b = (DummyClassifier(strategy="most_frequent") if cls else DummyRegressor()).fit(Xa, ytr)
    return b.score(Xb, yte) if cls else float(np.sqrt(mean_squared_error(yte, b.predict(Xb))))


def importance(model, Xb, yte, feature_names, cls):
    pi = permutation_importance(model, Xb[:1000], yte[:1000], n_repeats=5, random_state=42, scoring="accuracy" if cls else "r2")
    return pd.DataFrame({"feature": feature_names, "importance": pi.importances_mean}).sort_values("importance").tail(15)


def predict_one(P, sel, model, row, cls):
    x = P["pre"].transform(pd.DataFrame([row]))[:, sel]
    if cls:
        return P["classes"][int(model.predict(x)[0])], (model.predict_proba(x)[0] if hasattr(model, "predict_proba") else None)
    return float(model.predict(x)[0]), None


def export_model(P, sel, model, target):
    buf = io.BytesIO()
    joblib.dump(dict(pre=P["pre"], selected=sel, names=P["names"], model=model, classes=P["classes"], target=target), buf)
    return buf.getvalue()
