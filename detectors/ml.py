"""ML deauth detectors: RandomForest, GradientBoosting and an MLP ("lightweight neural network").

Input:   shared feature matrix df[FEATURES] + labels; model list/kwargs, balance and seed from config.
Process: optionally balances the TRAINING rows with SMOTE-NC (config `balance`): every real row is
         kept and synthetic attack rows are added. Validation/test/holdout are never resampled,
         and the rule-based detector has no training step, so it is unaffected.
         Builds each sklearn estimator with random_state = config seed, fits it on the SAME
         feature matrix the rule-based detector reads, and saves/loads it with joblib.
         The MLP is wrapped with a StandardScaler (gradient-based nets need scaled inputs); the
         scaler is part of the model, so the input features stay identical across detectors.
Output:  fitted MLDetector objects (predict -> 0/1, score -> P(attack)) and models/<name>.joblib.
"""
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detectors.base import Detector

ESTIMATORS = {
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "mlp": MLPClassifier,
}


class MLDetector(Detector):
    def __init__(self, name, model):
        self.name, self.model = name, model

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X).astype(int)

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]


def build(name, params, seed):
    if name not in ESTIMATORS:
        raise KeyError(f"Unknown model '{name}'; choose from {list(ESTIMATORS)}")
    est = ESTIMATORS[name](random_state=seed, **(params or {}))
    if name == "mlp":
        est = make_pipeline(StandardScaler(), est)
    return MLDetector(name, est)


def balance(X, y, cfg):
    """SMOTE-NC oversampling of the attack class. Categorical columns (config
    balance.categorical) are copied from neighbours, numeric ones interpolated; numeric columns
    that are whole numbers in the real data (counts, seq gaps, dBm) are rounded back to integers."""
    b = cfg.get("balance") or {}
    if b.get("method", "none") == "none":
        return X, y
    if b["method"] != "smote_nc":
        raise ValueError(f"Unknown balance.method '{b['method']}'; use none or smote_nc")
    cat = [X.columns.get_loc(c) for c in b["categorical"]]
    smote = SMOTENC(categorical_features=cat, sampling_strategy=b["sampling_strategy"],
                    k_neighbors=b["k_neighbors"], random_state=cfg["seed"])
    Xr, yr = smote.fit_resample(X, y)
    ints = [c for c in X.columns if c not in b["categorical"] and (X[c] % 1 == 0).all()]
    Xr[ints] = Xr[ints].round()
    print(f"[balance] SMOTE-NC: {len(X)} real rows ({int(y.sum())} attacks) -> {len(Xr)} rows "
          f"({int(yr.sum())} attacks, {len(Xr) - len(X)} synthetic)")
    return Xr, pd.Series(yr, name=y.name)


def train_all(X, y, cfg):
    """Balance (training rows only), fit every model listed in config, save to models_dir."""
    X, y = balance(X, y, cfg)
    out = Path(cfg["paths"]["models_dir"])
    out.mkdir(parents=True, exist_ok=True)
    detectors = []
    for name, params in cfg["models"].items():
        det = build(name, params, cfg["seed"]).fit(X, y)
        det.save(out / f"{name}.joblib")
        print(f"[ml] trained + saved {name}")
        detectors.append(det)
    return detectors


def load_all(cfg):
    out = Path(cfg["paths"]["models_dir"])
    return [Detector.load(out / f"{name}.joblib") for name in cfg["models"]]
