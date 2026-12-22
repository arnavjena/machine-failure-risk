"""Inputs measured at the machine. No IDs or diagnostic failure flags."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def features(raw):
    x = pd.DataFrame(index=raw.index)
    x["Speed"] = raw["Rotational speed [rpm]"]
    x["Torque"] = raw["Torque [Nm]"]
    x["Tool minutes"] = raw["Tool wear [min]"]
    x["Air temp"] = raw["Air temperature [K]"]
    x["Temperature gap"] = raw["Process temperature [K]"] - x["Air temp"]
    x["Power watts"] = x.Speed * x.Torque * 2 * np.pi / 60
    x["Wear x torque"] = x["Tool minutes"] * x.Torque
    for grade in ["L", "M", "H"]:
        x["Type " + grade] = (raw.Type == grade).astype(int)
    return x


def models():
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=13,
            n_jobs=2,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=125, max_depth=4, learning_rate=0.07, random_state=13, n_jobs=2
        ),
    }


def evaluate(y, risk, cut, inspection=25, loss=1000, success=0.6):
    alert = np.asarray(risk) >= cut
    hit = alert & (np.asarray(y) == 1)
    positives = int(np.sum(y))
    found = int(hit.sum())
    cost = alert.sum() * inspection + (positives - found * success) * loss
    return dict(
        cutoff=cut,
        alerts=int(alert.sum()),
        found=found,
        missed=positives - found,
        false_alarms=int(alert.sum() - found),
        precision=found / max(1, int(alert.sum())),
        recall=found / max(1, positives),
        cost=round(float(cost), 2),
    )
