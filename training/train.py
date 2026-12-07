"""Train an XGBoost fraud model and export artifacts for Lambda."""
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve)
from sklearn.model_selection import train_test_split

SEED = 42
TARGET_RECALL = 0.80          # business choice: catch at least 80% of fraud
DATA_PATH = "data/creditcard.csv"

df = pd.read_csv(DATA_PATH).drop(columns=["Time"])
FEATURES = [c for c in df.columns if c != "Class"]

X, y = df[FEATURES], df["Class"]

# 60 / 20 / 20 stratified split: train, validation (early stopping + threshold), test
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()

model = xgb.XGBClassifier(
    n_estimators=600,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=neg / pos,     # handle the class imbalance
    eval_metric="aucpr",
    early_stopping_rounds=30,
    tree_method="hist",
    random_state=SEED,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)

# Pick the threshold on the VALIDATION set: highest precision with recall >= target
val_scores = model.predict_proba(X_val)[:, 1]
prec, rec, thr = precision_recall_curve(y_val, val_scores)
ok = np.where(rec[:-1] >= TARGET_RECALL)[0]
best = ok[np.argmax(prec[:-1][ok])]
threshold = float(thr[best])

# Final, honest evaluation on the untouched TEST set
test_scores = model.predict_proba(X_test)[:, 1]
test_pred = (test_scores >= threshold).astype(int)
print(f"\nPR-AUC (test): {average_precision_score(y_test, test_scores):.4f}")
print(f"Threshold: {threshold:.4f}")
print(confusion_matrix(y_test, test_pred))
print(classification_report(y_test, test_pred, digits=4))

# Export artifacts
os.makedirs("src", exist_ok=True)
best_n = model.best_iteration + 1
booster = model.get_booster()[:best_n]
booster.save_model("src/model.json")

# Consistency check: the exported booster must reproduce the scores used for the threshold
check = booster.predict(xgb.DMatrix(X_test, feature_names=FEATURES))
assert np.allclose(check, test_scores, atol=1e-5), "exported model differs from trained model"
with open("src/config.json", "w") as f:
    json.dump({"features": FEATURES, "threshold": threshold}, f, indent=2)


def payload(i, row):
    return {"transaction_id": f"sample-{i}",
            "features": {k: float(row[k]) for k in FEATURES}}


# Sample payloads for unit tests and smoke tests (test split only)
test_df = X_test.copy()
test_df["score"] = test_scores
test_df["Class"] = y_test.values
fraud = test_df[(test_df.Class == 1) & (test_df.score >= threshold)] \
    .sort_values("score", ascending=False).head(5)
normal = test_df[(test_df.Class == 0) & (test_df.score < threshold)].sample(5, random_state=SEED)
samples = {
    "fraud": [payload(f"fraud-{i}", r) for i, (_, r) in enumerate(fraud.iterrows())],
    "normal": [payload(f"normal-{i}", r) for i, (_, r) in enumerate(normal.iterrows())],
}
with open("tests/samples.json", "w") as f:
    json.dump(samples, f)
print("Saved src/model.json, src/config.json, tests/samples.json")
