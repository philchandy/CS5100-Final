import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from student_project.feature_selection import apply_encoder, fit_encoder
from student_project.student_project import RandomForest, train_gb_pipeline

def fit_outer_preprocessing(outer_train_raw, outer_test_raw):
    '''
    Fit encoding strictly on outer train and apply to outer-test

    Returns X_outer_train_enc, X_outer_test_enc
    '''

    X_outer_train_enc, fitted = fit_encoder(outer_train_raw)
    X_outer_test_enc = apply_encoder(outer_test_raw, fitted)
    return X_outer_train_enc, X_outer_test_enc

def evaluate_model(y_test, y_proba, threshold=0.5):
    '''
    Compute threshold-free and threshold-based classification metrics 
    from predicted probs.
    '''
    y_true = y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.asarray(y_test)
    pr = np.asarray(y_proba, dtype=float)
    y_pred = (pr >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, pr)),
        "average_precision": float(average_precision_score(y_true, pr)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

def run_ablation_benchmark(
        outer_train_raw,
        outer_test_raw,
        y_outer_train,
        y_outer_test,
        selected_features,
        threshold=0.5,
        random_state=42,
):
    '''
    Train and evaluate 5 baseline models on untouched outer test set
    1. Full RF (39 features)
    2. Full GB (39 features)
    3. Pruned K RF (selected K features)
    4. Pruned K GB (selected K features)
    5. Logistic Regression (linear baseline on selected K features)
    '''

    X_train_full, X_test_full = fit_outer_preprocessing(outer_train_raw, outer_test_raw)

    #align pruned subset to frozen K selected features
    X_train_k = X_train_full.reindex(columns=selected_features, fill_value=0)
    X_test_k = X_test_full.reindex(columns=selected_features, fill_value=0)

    y_train_arr = (
        y_outer_train.to_numpy() if hasattr(y_outer_train, "to_numpy") else np.asarray(y_outer_train)
    )

    y_test_arr = (
        y_outer_test.to_numpy() if hasattr(y_outer_test, "to_numpy") else np.asarray(y_outer_test)
    )

    rows = []

    #full RF (39 features)
    rf_full = RandomForest(max_depth=4,n_estimators=20)
    rf_full.fit(X_train_full.to_numpy(), y_train_arr)
    rf_full_proba = rf_full.predict_proba(X_test_full.to_numpy())[:, 1]
    rows.append({
        "model": "Full RF",
        "n_features": X_train_full.shape[1],
        **evaluate_model(y_test_arr, rf_full_proba, threshold=threshold),
    })

    #full GB (39 features)
    gb_full = train_gb_pipeline(X_train_full, y_outer_train)
    gb_full_proba = gb_full.predict_proba(X_test_full)[:, 1]
    rows.append({
        "model": "Full GB",
        "n_features": X_train_full.shape[1],
        **evaluate_model(y_test_arr, gb_full_proba, threshold=threshold),
    })

    #pruned RF (selected K features)
    rf_k = RandomForest(max_depth=4,n_estimators=20)
    rf_k.fit(X_train_k.to_numpy(), y_train_arr)
    rf_k_proba = rf_k.predict_proba(X_test_k.to_numpy())[:, 1]
    rows.append({
        "model": f"Pruned RF (K={X_train_k.shape[1]} features)",
        "n_features": X_train_k.shape[1],
        **evaluate_model(y_test_arr, rf_k_proba, threshold=threshold),
    })

    #pruned GB (selected K features)
    gb_k = train_gb_pipeline(X_train_k, y_outer_train)
    gb_k_proba = gb_k.predict_proba(X_test_k)[:, 1]
    rows.append({
        "model": f"Pruned GB (K={X_train_k.shape[1]} features)",
        "n_features": X_train_k.shape[1],
        **evaluate_model(y_test_arr, gb_k_proba, threshold=threshold),
    })

    #logistic regression (selected K features)
    lr_k = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state))
    lr_k.fit(X_train_k, y_train_arr)
    lr_k_proba = lr_k.predict_proba(X_test_k)[:, 1]
    rows.append({
        "model": f"Logistic Regression (K={X_train_k.shape[1]} features)",
        "n_features": X_train_k.shape[1],
        **evaluate_model(y_test_arr, lr_k_proba, threshold=threshold),
    })

    return pd.DataFrame(rows)
