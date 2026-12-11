"""Эксперимент с ансамблем или полносвязной нейронной сетью."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(df).copy()
    cols_map = {str(c).lower(): c for c in X.columns}

    amount_col = next((cols_map[k] for k in cols_map if "amount" in k), None)
    duration_col = next((cols_map[k] for k in cols_map if "duration_of_credit" in k), None)
    age_col = next((cols_map[k] for k in cols_map if "age" in k), None)
    inst_col = next((cols_map[k] for k in cols_map if "instalment" in k), None)

    if amount_col and duration_col:
        amt = pd.to_numeric(X[amount_col], errors="coerce").fillna(0.0)
        dur = pd.to_numeric(X[duration_col], errors="coerce").replace(0, 1).fillna(1.0)
        X["credit_per_month"] = amt / dur
        X["log_amount"] = np.log1p(np.maximum(amt, 0.0))

    if amount_col and age_col:
        amt = pd.to_numeric(X[amount_col], errors="coerce").fillna(0.0)
        age = pd.to_numeric(X[age_col], errors="coerce").replace(0, 18).fillna(18.0)
        X["credit_to_age"] = amt / age

    if inst_col and duration_col:
        inst = pd.to_numeric(X[inst_col], errors="coerce").fillna(0.0)
        dur = pd.to_numeric(X[duration_col], errors="coerce").fillna(0.0)
        X["total_instalment_load"] = inst * dur

    return X


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)], remainder="drop")


def _build_selected_model(X_train: pd.DataFrame, seed: int) -> Pipeline:
    voting = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=350, max_depth=9, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=350, max_depth=10, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=1)),
            ("gb", GradientBoostingClassifier(n_estimators=160, learning_rate=0.04, max_depth=3, subsample=0.85, min_samples_leaf=8, random_state=seed)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(48, 24), activation="tanh", alpha=2.0, max_iter=500, random_state=seed)),
        ],
        voting="soft",
        weights=(2, 2, 2, 1),
        n_jobs=1,
    )
    return Pipeline([("prep", _build_preprocessor(X_train)), ("model", voting)])


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучите выбранную модель и верните вероятности, метки и метрики на test."""
    X_train = _engineer_features(data.train_features)
    X_test = _engineer_features(data.test_features)
    y_train = np.asarray(data.train_target).ravel()
    y_test = np.asarray(data.test_target).ravel()

    pipeline = _build_selected_model(X_train, seed=data.random_seed)
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return EnsembleResult(
        model_name="SoftVoting(RF + ExtraTrees + GradientBoosting + MLP)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
    )


def _find_dataset(filename: str = "german.csv") -> Path:
    matches = list(Path(".").rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Файл {filename} не найден")
    return matches[0]


def _run_experiments_and_export(seed: int = 42) -> None:
    csv_path = _find_dataset("german.csv")
    df = pd.read_csv(csv_path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(csv_path)

    target_col = "Creditability" if "Creditability" in df.columns else df.columns[0]
    X = df.drop(columns=[target_col])
    y_raw = df[target_col]
    y = (y_raw == 2).astype(int) if set(y_raw.dropna().unique()) == {1, 2} else y_raw.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr_fe, X_te_fe = _engineer_features(X_train), _engineer_features(X_test)
    prep = _build_preprocessor(X_tr_fe)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    models: dict[str, Any] = {
        "RandomForest (default)": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
        "RandomForest (tuned)": RandomForestClassifier(n_estimators=350, max_depth=9, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=1),
        "ExtraTrees (tuned)": ExtraTreesClassifier(n_estimators=350, max_depth=10, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=1),
        "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.1, random_state=seed),
        "GradientBoosting (tuned)": GradientBoostingClassifier(n_estimators=160, learning_rate=0.04, max_depth=3, subsample=0.85, min_samples_leaf=8, random_state=seed),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.5, random_state=seed),
        "MLPClassifier (48-24, tanh)": MLPClassifier(hidden_layer_sizes=(48, 24), activation="tanh", alpha=2.0, max_iter=500, random_state=seed),
    }

    experiments_summary = []
    for name, estimator in models.items():
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        cv_auc = float(cross_val_score(pipe, X_tr_fe, y_train, cv=cv, scoring="roc_auc").mean())
        pipe.fit(X_tr_fe, y_train)
        probs = pipe.predict_proba(X_te_fe)[:, 1]
        preds = (probs >= 0.5).astype(int)
        experiments_summary.append({
            "model_name": name,
            "cv_roc_auc": round(cv_auc, 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        })

    final_res = run_ensemble_experiment(EnsembleInput(X_train, y_train, X_test, y_test, random_seed=seed))
    experiments_summary.append({
        "model_name": final_res.model_name,
        "cv_roc_auc": None,
        "test_roc_auc": round(final_res.roc_auc, 4),
        "accuracy": round(final_res.accuracy, 4),
        "precision": round(final_res.precision, 4),
        "recall": round(final_res.recall, 4),
        "f1": round(final_res.f1, 4),
    })

    payload = {
        "random_seed": seed,
        "split": {"train_size": int(len(X_train)), "test_size": int(len(X_test)), "stratified": True},
        "selected_model": {
            "model_name": final_res.model_name,
            "roc_auc": round(final_res.roc_auc, 4),
            "accuracy": round(final_res.accuracy, 4),
            "precision": round(final_res.precision, 4),
            "recall": round(final_res.recall, 4),
            "f1": round(final_res.f1, 4),
        },
        "experiments": experiments_summary,
    }

    Path("experiment_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _run_experiments_and_export()
