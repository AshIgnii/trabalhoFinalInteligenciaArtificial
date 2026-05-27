import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def train_isolation_forest(x: pd.DataFrame, contamination: float) -> tuple[np.ndarray, np.ndarray]:
    print(f"\n[Isolation Forest] Treinando (contamination={contamination:.6f})...")
    start = time.time()

    model = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    raw_pred = model.fit_predict(x)
    scores = -model.score_samples(x)

    y_pred = np.where(raw_pred == -1, 1, 0)
    print(f"[Isolation Forest] Concluído em {time.time() - start:.1f}s")
    return y_pred, scores


def train_lof(x: pd.DataFrame, contamination: float) -> tuple[np.ndarray, np.ndarray]:
    print(f"\n[LOF] Treinando em {len(x)} amostras (pode levar vários minutos)...")
    start = time.time()

    model = LocalOutlierFactor(
        n_neighbors=100,
        contamination=contamination,
        n_jobs=-1,
    )
    raw_pred = model.fit_predict(x)
    scores = -model.negative_outlier_factor_

    y_pred = np.where(raw_pred == -1, 1, 0)
    print(f"[LOF] Concluído em {time.time() - start:.1f}s")
    return y_pred, scores
