""" Train the model to predict baseline CES from synthetic erg session data. """

import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
csv_path = ROOT / "data" / "synthetic_erg_sessions.csv"

df = pd.read_csv(csv_path)

# calculate the baseline CES (watts per kg)
df["ces_baseline"] = df["avg_power_w"] / df["mass_kg"]

X = pd.get_dummies(df[["modality","duration_s","avg_pace_s_per_500m","avg_power_w","mass_kg"]],
                   columns=["modality"], drop_first=True)
y = df["ces_baseline"]

# train/test split + train a tiny tree
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=42).fit(Xtr, ytr)

pred = model.predict(Xte)
print("MAE:", round(mean_absolute_error(yte, pred), 3), "R2:", round(r2_score(yte, pred), 3))
joblib.dump({"model": model, "feature_cols": list(X.columns)}, "model.joblib")
