from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor

DATA = Path(__file__).resolve().parent / "house_price_preprocessing"
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
X_train, y_train = train.drop(columns="price").astype(float), train["price"]
X_test, y_test = test.drop(columns="price").astype(float), test["price"]

mlflow.sklearn.autolog()

# Tracking URI dan experiment diatur oleh `mlflow run`
with mlflow.start_run() as run:
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(n_estimators=200, min_samples_leaf=1,
                                        max_features=0.3, random_state=42),
        func=np.log1p, inverse_func=np.expm1)
    model.fit(X_train, y_train)
    mlflow.log_metric("test_r2_score", model.score(X_test, y_test))
    Path(__file__).with_name("run_id.txt").write_text(run.info.run_id)
