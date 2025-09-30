from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score

@dataclass
class OOSPredictions:
    proba: pd.Series
    labels: pd.Series

def time_series_oos_predictions(X: pd.DataFrame, y: pd.Series, model) -> OOSPredictions:
    tscv = TimeSeriesSplit(n_splits=5)
    proba = pd.Series(index=X.index, dtype=float)
    labels = pd.Series(index=X.index, dtype=int)
    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        fitted = model.fit(X_tr, y_tr)
        p = fitted.predict_proba(X_te)[:, 1]
        yhat = (p > 0.5).astype(int)
        proba.iloc[test_idx] = p
        labels.iloc[test_idx] = yhat
    mask = proba.notna()
    return OOSPredictions(proba=proba[mask], labels=labels[mask])

def evaluate(y_true: pd.Series, proba: pd.Series, labels: pd.Series) -> Dict:
    return {
        "oos_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, labels)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, labels)),
        "recall": float(recall_score(y_true, labels)),
        "f1": float(f1_score(y_true, labels)),
    }

def build_models() -> Dict[str, object]:
    return {
        "logreg": make_pipeline(StandardScaler(with_mean=True, with_std=True), LogisticRegression(max_iter=1000)),
        "rf": RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1),
    }